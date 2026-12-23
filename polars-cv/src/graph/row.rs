//! One row's node outputs, and how a step runs over them.
//!
//! Two halves of one rule: **a step reads another node only as one of its
//! [`operands`](GraphStep::operands)**, at one place.
//!
//! - [`RowOutputs`] holds the row's node outputs. Its storage is private to
//!   this module; the executor reads another node's output for a step only
//!   through [`RowOutputs::operands`], over positions computed once at compile
//!   time from the step's own `operands()`. A null operand nulls the reader
//!   there, for every step alike.
//! - [`run_step`] is every non-fusable step's body. It receives its input and
//!   the operands already gathered, so it cannot reach any other node; the
//!   buffers it reads are taken through the step's declared domains
//!   (`input_domains` for the input, `operand_domains` for the operands) and
//!   validated against their concrete shapes and dtypes in one call.
//!
//! The executor's arms do not repeat flush → buffer read → operand lookup by
//! id → validation → execute per step with their own error strings, and
//! `rasterize(shape=<node>)` has no resolver of its own: this is the one path.

use std::borrow::Cow;
use std::cell::RefCell;
use std::sync::Arc;

use crate::graph::node_output::NodeOutput;
use smallvec::SmallVec;
use view_buffer::geometry::label::{label_plane, reduce_regions, region_pixels, LabelRegionMode};
use view_buffer::ops::reduction::SharedSum;
use view_buffer::ops::Domain;
use view_buffer::ViewBuffer;

use super::step::GraphStep;
use crate::catalog::graph::Role;
use crate::namespaces::exec::{execute_geometry_op, execute_region_op};
use crate::params::ParamCtx;

/// The operands one step reads, in `operands()` order.
pub(crate) type Operands<'o> = SmallVec<[&'o NodeOutput; 4]>;

/// One row's node outputs, by position in the compiled plan. `None` is a node
/// with no output this row (a null input, a null per-row parameter, a source
/// error under `on_error="null"`).
pub(crate) struct RowOutputs {
    outputs: Vec<Option<NodeOutput>>,
    regions: RegionCache,
    /// Each node's output added up, for the reductions that read it
    /// directly ([`RowOutputs::sum`]).
    sums: Vec<SharedSum>,
}

/// One row's contour regions, rasterised once for every `label_reduce` that
/// scores a map over them (`region_stats` runs one per map): the same
/// contour column, region mode and plane give the same pixels, so the scan
/// that finds them (most of a label reduction's cost) runs once per row.
/// Owned by [`RowOutputs`], so it is forgotten with the row's outputs.
#[derive(Default)]
pub(crate) struct RegionCache {
    entries: RefCell<Vec<(RegionKey, Regions)>>,
}

/// What a row's regions depend on: the contour column, the region mode and
/// the `(height, width)` of the plane they are found in.
type RegionKey = (usize, LabelRegionMode, (usize, usize));

/// Each contour's pixels, as `region_pixels` finds them.
type Regions = Arc<Vec<Vec<usize>>>;

impl RegionCache {
    /// The regions for `key`, from `compute` the first time this row asks.
    fn get(&self, key: RegionKey, compute: impl FnOnce() -> Vec<Vec<usize>>) -> Regions {
        if let Some((_, regions)) = self.entries.borrow().iter().find(|(k, _)| *k == key) {
            return Arc::clone(regions);
        }
        let regions = Arc::new(compute());
        self.entries.borrow_mut().push((key, Arc::clone(&regions)));
        regions
    }

    fn clear(&self) {
        self.entries.borrow_mut().clear();
    }
}

impl RowOutputs {
    pub(crate) fn new(nodes: usize) -> Self {
        RowOutputs {
            outputs: vec![None; nodes],
            regions: RegionCache::default(),
            sums: (0..nodes).map(|_| SharedSum::default()).collect(),
        }
    }

    /// Forget the previous row.
    pub(crate) fn clear(&mut self) {
        self.outputs.iter_mut().for_each(|o| *o = None);
        self.regions.clear();
        self.sums.iter().for_each(|sum| sum.set(None));
    }

    /// Node `node`'s output added up this row, shared by the nodes whose
    /// first step reduces it (`statistics` runs one per statistic): only a
    /// step that reads that output itself, before any other step, may be
    /// given it.
    pub(crate) fn sum(&self, node: usize) -> &SharedSum {
        &self.sums[node]
    }

    /// This row's contour regions, shared by the steps that score over them.
    pub(crate) fn regions(&self) -> &RegionCache {
        &self.regions
    }

    /// The input of a node that reads node `upstream`: moved out when the
    /// reader is the last to read it (its buffer may then be written in
    /// place), shared otherwise.
    pub(crate) fn input(&mut self, upstream: usize, take: bool) -> Option<NodeOutput> {
        if take {
            self.outputs[upstream].take()
        } else {
            self.outputs[upstream].clone()
        }
    }

    /// The outputs a step reads, at the positions its operands compiled to;
    /// `None` when any of them has no output this row, which nulls the reader.
    pub(crate) fn operands(&self, positions: &[usize]) -> Option<Operands<'_>> {
        positions
            .iter()
            .map(|&i| self.outputs[i].as_ref())
            .collect()
    }

    /// Drop node `node`'s output: its last reader has run.
    pub(crate) fn release(&mut self, node: usize) {
        self.outputs[node] = None;
    }

    /// Node `node`'s output this row.
    pub(crate) fn set(&mut self, node: usize, output: NodeOutput) {
        self.outputs[node] = Some(output);
    }

    /// A graph output's node, for encoding.
    pub(crate) fn output(&self, node: usize) -> Option<&NodeOutput> {
        self.outputs[node].as_ref()
    }
}

/// What a step may share with the row's other steps.
pub(crate) struct RowShared<'r> {
    /// The row's contour regions ([`RowOutputs::regions`]).
    pub(crate) regions: &'r RegionCache,
    /// The step's input added up ([`RowOutputs::sum`]), when that input is
    /// a node's output unchanged; `None` after any other step.
    pub(crate) sum: Option<&'r SharedSum>,
}

/// Run one non-fusable step over its input and its gathered operands.
///
/// `name` is the op's wire name, which prefixes every error the step raises.
/// Fusable buffer ops (`GraphStep::Buffer`) never reach here: the executor
/// accumulates them into one fused segment.
pub(crate) fn run_step(
    step: &GraphStep,
    name: &str,
    input: NodeOutput,
    operands: &[&NodeOutput],
    ctx: &ParamCtx<'_>,
    row_idx: usize,
    shared: RowShared<'_>,
) -> Result<NodeOutput, String> {
    let RowShared { regions, sum } = shared;
    let named = |e: String| format!("{name}: {e}");
    let buffers = || step_buffers(step, name, &input, operands);
    match step {
        GraphStep::Buffer(_) => Err(format!(
            "internal: {name} is a fusable op and runs in a fused segment"
        )),
        GraphStep::Geometry(op) => {
            // A canvas taken from another node: its height and width.
            let op = match operands {
                [] => Cow::Borrowed(op),
                [canvas] => {
                    let canvas = operand_buffer(step, name, canvas)?;
                    let &[height, width, ..] = canvas.shape() else {
                        return Err(named(format!(
                            "the canvas must be at least 2-D, got shape {:?}",
                            canvas.shape()
                        )));
                    };
                    Cow::Owned(op.clone().with_canvas(height as u32, width as u32))
                }
                _ => return Err(named("reads at most one canvas".into())),
            };
            execute_geometry_op(input, &op)
        }
        GraphStep::Reduction(op) => {
            let [buf] = exactly(name, buffers()?)?;
            // `sum` is this buffer's when the step reads a node's output
            // as it stands; the engine decides which reductions use it.
            let result = match sum {
                Some(sum) => op.execute_sharing(&buf, sum),
                None => op.execute(&buf),
            };
            // The op's declared output domain (the same authority the
            // planner reads) decides scalar vs buffer — not the result's
            // shape, which is also [1] for an axis reduction of a 1-D buffer.
            if op.output_domain() == Domain::Scalar {
                result.scalar_f64().map(NodeOutput::Scalar).ok_or_else(|| {
                    named(format!(
                        "a scalar reduction produced shape {:?}",
                        result.shape()
                    ))
                })
            } else {
                Ok(NodeOutput::from_buffer(result))
            }
        }
        // The fallible buffer steps: a data error (a value past a histogram's
        // range, past a lookup table) is the row's `Err`, which an engine op
        // cannot report.
        GraphStep::Histogram(op) => {
            let [buf] = exactly(name, buffers()?)?;
            op.execute(&buf).map(NodeOutput::from_buffer).map_err(named)
        }
        GraphStep::Lut(op) => {
            let [buf] = exactly(name, buffers()?)?;
            op.execute(&buf).map(NodeOutput::from_buffer).map_err(named)
        }
        GraphStep::PerceptualHash(op) => {
            let [buf] = exactly(name, buffers()?)?;
            // Converts to u8 image format and returns a 1-D u8 buffer: the
            // planned `vector` domain selects the List encoding at sink time.
            Ok(NodeOutput::from_buffer(
                view_buffer::ops::phash::apply_perceptual_hash((*buf).clone(), op.clone()),
            ))
        }
        GraphStep::Graph(graph) => match graph.role() {
            Role::Binary(op, _) => {
                // Two scalars meet as one-value buffers (`read_buffer`); the
                // planner holds them to one shape, so both are scalars.
                let scalar = input.domain() == Domain::Scalar;
                let [a, b] = exactly(name, buffers()?)?;
                let out = op.execute(&a, &b);
                if scalar {
                    out.scalar_f64()
                        .map(NodeOutput::Scalar)
                        .ok_or_else(|| named(format!("two scalars gave shape {:?}", out.shape())))
                } else {
                    Ok(NodeOutput::from_buffer(out))
                }
            }
            Role::ApplyMask { invert, .. } => {
                let [image, mask] = exactly(name, buffers()?)?;
                Ok(NodeOutput::from_buffer(view_buffer::apply_mask(
                    &image, &mask, *invert,
                )))
            }
            Role::ReduceMasked {
                reduction, axis, ..
            } => {
                let [image, mask] = exactly(name, buffers()?)?;
                Ok(
                    match view_buffer::ops::reduce_masked(&image, &mask, *reduction, axis) {
                        view_buffer::ops::Masked::Scalar(value) => NodeOutput::from_scalar(value),
                        view_buffer::ops::Masked::Along(buf) => NodeOutput::from_buffer(buf),
                    },
                )
            }
            Role::MaskedSelect { .. } => {
                let [image, mask] = exactly(name, buffers()?)?;
                Ok(NodeOutput::from_buffer(view_buffer::ops::masked_select(
                    &image, &mask,
                )))
            }
            Role::NormalizePercentileMasked { low, high, .. } => {
                let [image, mask] = exactly(name, buffers()?)?;
                // The dtype the planner planned: the op's own rule, which
                // holds the default for an absent `out_dtype`.
                let out_dtype = graph.output_dtype_rule().resolve(image.dtype());
                Ok(NodeOutput::from_buffer(
                    view_buffer::ops::normalize_percentile_masked(
                        &image, &mask, *low, *high, out_dtype,
                    ),
                ))
            }
            Role::ResizeLike { filter, .. } => {
                let [image, like] = exactly(name, buffers()?)?;
                let (height, width) = (like.shape()[0] as u32, like.shape()[1] as u32);
                let resize = view_buffer::ops::ViewDto::Image(view_buffer::ops::ImageOp {
                    kind: view_buffer::ops::ImageOpKind::Resize {
                        height,
                        width,
                        filter: *filter,
                    },
                });
                // The engine's resize, validated by its own contract.
                let expr = view_buffer::ViewExpr::new_source((*image).clone())
                    .try_apply_op(resize)
                    .map_err(|e| named(e.to_string()))?;
                Ok(NodeOutput::from_buffer(expr.plan().execute()))
            }
            Role::ChannelMerge { .. } => {
                let all = buffers()?;
                let refs: Vec<&ViewBuffer> = all.iter().map(Arc::as_ref).collect();
                Ok(NodeOutput::from_buffer(view_buffer::apply_channel_merge(
                    &refs,
                )))
            }
            Role::Regions(op, _) => {
                let [other] = operands else {
                    return Err(format!("internal: {name} reads one other set"));
                };
                execute_region_op(op, &input, other)
            }
            Role::AssertShape { dims, exact } => {
                let shape: Vec<usize> = match &input {
                    NodeOutput::Buffer(buf) => buf.shape().to_vec(),
                    NodeOutput::Vector(vals) => vec![vals.len()],
                    other => {
                        return Err(format!(
                            "assert_shape() declares a shape, but the data here is {}",
                            other.domain().name()
                        ))
                    }
                };
                check_declared_shape(&shape, dims, *exact)?;
                Ok(input)
            }
            Role::ExtractShape => {
                let [buf] = exactly(name, buffers()?)?;
                Ok(NodeOutput::from_vector(
                    buf.shape().iter().map(|&d| d as f64).collect(),
                ))
            }
            Role::LabelReduce {
                contours,
                reduction,
                region_mode,
            } => {
                let [buf] = exactly(name, buffers()?)?;
                let contours_col = contours.0;
                let column = ctx.col(contours_col).map_err(|e| e.to_string())?;
                let (series, row) = column.at(row_idx);
                let contours = crate::namespaces::columns::ContourColumn::new(series)
                    .row(row)
                    .map_err(|e| named(format!("contour parsing failed: {e}")))?;
                let Some(contours) = contours else {
                    return Ok(NodeOutput::from_vector(Vec::new()));
                };
                // A value per region, in a vector with no null to give one.
                let contours = crate::namespaces::columns::all_present(contours, "contour")
                    .map_err(|e| named(e.to_string()))?;
                let (height, width) = label_plane(&buf).map_err(named)?;
                let found = regions.get((contours_col, *region_mode, (height, width)), || {
                    region_pixels(&contours, width, height, *region_mode)
                });
                Ok(NodeOutput::from_vector(reduce_regions(
                    &buf, &found, *reduction,
                )))
            }
            Role::Crops {
                regions,
                height,
                width,
                filter,
            } => {
                let [image] = exactly(name, buffers()?)?;
                let column = ctx.col(regions.0).map_err(|e| e.to_string())?;
                let (series, row) = column.at(row_idx);
                let boxes = crate::namespaces::columns::RegionColumn::new(series)
                    .row(row)
                    .map_err(|e| named(format!("reading the regions: {e}")))?
                    .unwrap_or_default();
                // A crop per region, stacked: the stack has no null crop.
                let boxes = crate::namespaces::columns::all_present(boxes, "region")
                    .map_err(|e| named(e.to_string()))?;
                // `validate` has held the image to [H, W] or [H, W, C].
                let (h, w) = (image.shape()[0], image.shape()[1]);
                let windows = boxes
                    .iter()
                    .enumerate()
                    .map(|(k, b)| {
                        b.pixel_window(h, w).ok_or_else(|| {
                            named(format!(
                                "region {k} ({{x: {}, y: {}, width: {}, height: {}}}) has \
                                 no pixel inside the {h}x{w} image",
                                b.x, b.y, b.width, b.height
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                // The stack's shape with its count, which only the row knows
                // (`step_buffers` held every size the rule knows to the budget).
                let known = view_buffer::ops::shape_rule::known_dims(image.shape());
                let stack: Vec<usize> = graph
                    .shape()
                    .dims(&[&known])
                    .ok_or_else(|| named("internal: a stack of crops has no shape".into()))?
                    .into_iter()
                    .map(|d| d.known().unwrap_or(windows.len()))
                    .collect();
                view_buffer::ops::validation::check_output_shape(
                    &stack,
                    image.dtype(),
                    image.shape().iter().product::<usize>() as u64,
                )
                .map_err(|e| named(e.to_string()))?;
                view_buffer::ops::crop_resize_stack(&image, &windows, *height, *width, *filter)
                    .map(NodeOutput::from_buffer)
                    .map_err(named)
            }
        },
    }
}

/// The buffers a buffer-reading step consumes — its input, then each operand —
/// read through its declared domains and validated, together, against their
/// concrete shapes and dtypes: the one place a step meets its own validation
/// at run time.
fn step_buffers(
    step: &GraphStep,
    name: &str,
    input: &NodeOutput,
    operands: &[&NodeOutput],
) -> Result<SmallVec<[Arc<ViewBuffer>; 4]>, String> {
    let mut buffers: SmallVec<[Arc<ViewBuffer>; 4]> = SmallVec::new();
    buffers.push(read_buffer(input, step, &step.input_domains(), name)?);
    for operand in operands {
        buffers.push(operand_buffer(step, name, operand)?);
    }
    {
        let shapes: SmallVec<[&[usize]; 4]> = buffers.iter().map(|b| b.shape()).collect();
        let dtypes: SmallVec<[view_buffer::DType; 4]> = buffers.iter().map(|b| b.dtype()).collect();
        step.validate_concrete(&shapes, &dtypes)
            .map_err(|e| format!("{name}: {e}"))?;
    }
    Ok(buffers)
}

/// The `N` buffers a step reads, or an internal error: the executor gathers
/// one operand per `operands()` entry, so a count that differs is a bug here.
fn exactly<const N: usize>(
    name: &str,
    buffers: SmallVec<[Arc<ViewBuffer>; 4]>,
) -> Result<[Arc<ViewBuffer>; N], String> {
    let got = buffers.len();
    buffers
        .into_iter()
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| format!("internal: {name} reads {N} buffer(s), got {got}"))
}

/// An operand's buffer, through the step's declared operand domains.
fn operand_buffer(
    step: &GraphStep,
    name: &str,
    operand: &NodeOutput,
) -> Result<Arc<ViewBuffer>, String> {
    read_buffer(
        operand,
        step,
        &step.operand_domains(),
        &format!("{name}'s operand"),
    )
}

/// Whether a runtime `NodeOutput::Vector` may be read as a 1-D buffer here.
///
/// The planner's `vector` *domain* and the runtime `Vector` *representation*
/// are not the same set. `perceptual_hash` and the histogram vector
/// modes plan as `vector` but execute as `Buffer`, so the only steps that
/// ever receive a runtime `Vector` are those fed by `ExtractShape`,
/// `LabelReduce` or a contour measure.
///
/// Coercing one is sound only where the step's published output shape
/// derives from *this* operand alone.
///
/// - `Reduction` qualifies: rank and domain fold from its single input, so
///   `extract_shape().reduce("sum")` plans and executes the same scalar.
/// - `Binary` does **not**. Its output shape is both operands' one shape,
///   so it does not derive from this operand alone. (Coercing once let a
///   vector broadcast against a rank-3 image, executing at rank 3 after
///   the plan promised rank 1. Binary ops now broadcast nothing and the
///   planner refuses that pair where it is written; this keeps the
///   runtime representation from being read as what the plan did not
///   check.)
///
/// A `Buffer` step does not ask: its segment reads the vector
/// (`compiled::run::run_segment`).
///
/// Exhaustive, so a new variant has to answer this question rather than
/// inherit an answer.
fn vector_reads_as_buffer(step: &GraphStep) -> bool {
    match step {
        GraphStep::Reduction(_) => true,
        GraphStep::Buffer(_)
        | GraphStep::Geometry(_)
        | GraphStep::Histogram(_)
        | GraphStep::Lut(_)
        | GraphStep::PerceptualHash(_) => false,
        GraphStep::Graph(graph) => match graph.role() {
            Role::Binary(..)
            | Role::Regions(..)
            | Role::ApplyMask { .. }
            | Role::ReduceMasked { .. }
            | Role::MaskedSelect { .. }
            | Role::NormalizePercentileMasked { .. }
            | Role::ResizeLike { .. }
            | Role::ChannelMerge { .. }
            | Role::ExtractShape
            | Role::AssertShape { .. }
            | Role::LabelReduce { .. }
            | Role::Crops { .. } => false,
        },
    }
}

/// The buffer `output` holds, honouring the step's *declared* domains.
///
/// **Read the contract; never restate it.** `accepted` is the step's own
/// declaration (`input_domains` or `operand_domains`), the single authority
/// the planner validates against through `Plan::push`. It decides
/// *rejection*; `vector_reads_as_buffer` decides the narrower question of
/// whether a runtime vector can stand in for a buffer, which the domain
/// vocabulary alone cannot answer.
fn read_buffer(
    output: &NodeOutput,
    step: &GraphStep,
    accepted: &[Domain],
    what: &str,
) -> Result<Arc<ViewBuffer>, String> {
    match output {
        NodeOutput::Buffer(buf) => Ok(Arc::clone(buf)),
        // A scalar, where the step declares it reads one, is a one-value
        // buffer; the step gives a scalar back.
        NodeOutput::Scalar(value) if accepted.contains(&Domain::Scalar) => {
            Ok(Arc::new(ViewBuffer::from_scalar(*value)))
        }
        NodeOutput::Vector(vals) if vector_reads_as_buffer(step) => {
            Ok(Arc::new(ViewBuffer::from_vec(vals.as_ref().clone())))
        }
        NodeOutput::Vector(_) if accepted.contains(&Domain::Vector) => Err(format!(
            "{what} declares it accepts a vector, but cannot read one whose \
             rank the plan did not fix: its output shape depends on another \
             operand. Reduce or rasterize the vector first."
        )),
        _ => Err(format!(
            "{what} accepts {} input but received {:?}",
            accepted
                .iter()
                .map(|d| format!("{d:?}"))
                .collect::<Vec<_>>()
                .join(" or "),
            output.domain()
        )),
    }
}

/// Check one row's shape against an `assert_shape` declaration: the
/// declaration applied to the row's shape ([`crate::plan::apply_declaration`],
/// the reading the planner applies too).
///
/// The declaration is the user's statement about their data, so a mismatch is
/// reported as theirs: it names what they wrote and what arrived.
fn check_declared_shape(shape: &[usize], dims: &[Option<u32>], exact: bool) -> Result<(), String> {
    let declared: Vec<Option<usize>> = dims.iter().map(|d| d.map(|d| d as usize)).collect();
    let row = crate::plan::PlannedShape::Ranked(shape.iter().map(|&n| Some(n)).collect());
    if crate::plan::apply_declaration(&row, &declared, exact).is_ok() {
        return Ok(());
    }
    let size = |d: &Option<usize>| d.map_or("None".to_string(), |d| d.to_string());
    let written = if exact {
        format!(
            "dims=[{}]",
            declared.iter().map(size).collect::<Vec<_>>().join(", ")
        )
    } else {
        declared
            .iter()
            .enumerate()
            .filter_map(|(axis, d)| {
                d.map(|d| format!("{}={d}", crate::plan::declared_name(axis, false)))
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    Err(format!(
        "assert_shape({written}) does not hold: the data is {shape:?}. An assertion states \
         what the data is; it does not change it. Correct the assertion, or drop it \
         and let the planner infer the shape."
    ))
}

#[cfg(test)]
mod region_cache_tests {
    use super::*;
    use std::cell::Cell;

    /// A row's regions are found once per contour column, region mode and
    /// plane, and forgotten with the row.
    #[test]
    fn a_rows_regions_are_found_once_per_key() {
        let mut row = RowOutputs::new(1);
        let scans = Cell::new(0);
        let get = |row: &RowOutputs, key: RegionKey| {
            row.regions().get(key, || {
                scans.set(scans.get() + 1);
                vec![vec![key.0]]
            })
        };
        let key = (0, LabelRegionMode::Interior, (4, 5));
        assert_eq!(*get(&row, key), vec![vec![0]]);
        assert_eq!(*get(&row, key), vec![vec![0]]);
        assert_eq!(scans.get(), 1, "the same regions are not found again");
        for other in [
            (1, LabelRegionMode::Interior, (4, 5)),
            (0, LabelRegionMode::Bbox, (4, 5)),
            (0, LabelRegionMode::Interior, (5, 4)),
        ] {
            get(&row, other);
        }
        assert_eq!(
            scans.get(),
            4,
            "another column, mode or plane is found anew"
        );
        row.clear();
        get(&row, key);
        assert_eq!(scans.get(), 5, "the next row finds its own");
    }
}
