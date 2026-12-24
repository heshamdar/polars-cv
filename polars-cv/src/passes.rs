//! The logical optimisation passes, and the ones that rewrite one node's op
//! list.
//!
//! Each node pass returns the node's new op order as indices into the old list (a
//! subset for a deletion, a permutation for a reorder), or `None` when nothing
//! changes. `graph::optimize` applies it and plans the kept ops again, so a
//! pass decides *what* the ops become and never maintains per-position state
//! itself.
//!
//! The decisions read only the op contracts (`GraphStep`) and the per-boundary
//! states the planner recorded; there is no op name in here.

use pyo3::prelude::*;
use view_buffer::ops::{Dim, WindowPast};
use view_buffer::IdentityRule;

use crate::plan::State;

/// Every logical optimisation pass, by the name `OptFlags` knows it by, in
/// the order a round applies them ([`crate::graph::optimize`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogicalPass {
    /// Compute each distinct value once, and fuse each linear run of ops
    /// into one node. Graph scope: [`crate::graph::share`].
    CommonSubexpressionElimination,
    /// Delete ops that provably change nothing. Node scope.
    IdentityElimination,
    /// Hoist a crop earlier past the pointwise ops before it. Node scope.
    SpatialWindowPushdown,
    /// Take a crop before the filter it follows, grown by the filter's
    /// reach. Node scope.
    NeighborhoodWindowPushdown,
}

view_buffer::naming::named_variants!(LogicalPass: "A logical optimisation pass (``OptFlags`` field names)." {
    "common_subexpression_elimination" => CommonSubexpressionElimination,
    "identity_elimination" => IdentityElimination,
    "spatial_window_pushdown" => SpatialWindowPushdown,
    "neighborhood_window_pushdown" => NeighborhoodWindowPushdown,
});

impl LogicalPass {
    /// One line on what the pass does (the catalogue's `summary`).
    pub fn summary(self) -> &'static str {
        match self {
            LogicalPass::CommonSubexpressionElimination => {
                "Compute each distinct value once — the same op on the same inputs, however the pipelines were written — and fuse each linear run of ops no other node reads into one node."
            }
            LogicalPass::IdentityElimination => {
                "Delete no-op operations — a zero pad, a same-dtype cast, a full-frame crop — that preserve their input byte for byte."
            }
            LogicalPass::SpatialWindowPushdown => {
                "Hoist a spatial window (a crop/ROI) earlier past ops it commutes with, so upstream ops process fewer pixels."
            }
            LogicalPass::NeighborhoodWindowPushdown => {
                "Take a crop before the filter it follows (a blur, a morphology, a convolution), grown by the filter's reach, so the filter runs on the window instead of the whole image."
            }
        }
    }
}

/// One optimisation pass, as the catalogue describes it.
#[derive(serde::Serialize)]
struct PassDesc {
    name: &'static str,
    /// `logical` (rewrites the graph before it is compiled,
    /// `graph::optimize`) or `engine` (a per-row lowering in view-buffer,
    /// toggled through `OptConfig`).
    tier: &'static str,
    summary: &'static str,
}

/// Every optimisation pass, in the order they apply: the logical ones
/// (`LogicalPass`), then the engine's (`view_buffer::ENGINE_PASSES`). The
/// Python `OptFlags` and `OPTIMIZATION_PASSES` are generated from it.
pub fn pass_catalog_json() -> String {
    let logical = LogicalPass::NAMED.iter().map(|(name, pass)| PassDesc {
        name,
        tier: "logical",
        summary: pass.summary(),
    });
    let engine = view_buffer::ENGINE_PASSES
        .iter()
        .map(|(name, summary)| PassDesc {
            name,
            tier: "engine",
            summary,
        });
    let passes: Vec<PassDesc> = logical.chain(engine).collect();
    let mut text = serde_json::to_string_pretty(&passes).expect("the catalogue serializes");
    text.push('\n');
    text
}

/// The pass catalogue (see [`pass_catalog_json`]).
#[pyfunction]
pub(crate) fn pass_catalog() -> String {
    pass_catalog_json()
}

/// Whether a rewrite keeps what a row gives: its array, or that it is null,
/// or that it fails. Every pass asks here and nowhere else, so the
/// conditions are written once; a pass that read an op's
/// `spatial_dependency` or `identity_rule` for itself would be assembling
/// them a second time. What an op's declarations let a window do is
/// `view_buffer::ops::window_past`, which the engine's own window pass reads
/// too; a plan adds what only a plan does not know.
///
/// Two conditions hold for every rewrite. The op has no per-row parameter
/// ([`TypedOp::is_static`](crate::catalog::TypedOp::is_static)): a null one
/// ends the row where the op stands, so the op can be neither removed nor
/// passed. And what it may refuse survives the rewrite
/// ([`Refusal`](view_buffer::ops::Refusal)).
mod legal {
    use crate::catalog::TypedOp;
    use view_buffer::ops::WindowPast;

    /// What the step's declarations allow (`view_buffer::ops::window_past`),
    /// and besides them: a window stays behind a step that reads another node
    /// (which the window would leave full-size) or has a per-row parameter
    /// (its input's shape through `this`, which the window would shrink, or
    /// a column, whose null ends the row there).
    pub(super) fn window_past(step: &TypedOp) -> WindowPast {
        if step.reads_other_nodes() || !step.is_static() {
            return WindowPast::Stop;
        }
        view_buffer::ops::window_past(step.spatial_dependency(), step.refusal(), &step.shape())
    }

    /// Whether `step` is a spatial window a pass may take earlier: one with
    /// no per-row parameter. Through `this` an earlier position is another
    /// input shape, and a column's null would end the row before the steps
    /// the window was moved ahead of.
    pub(super) fn movable_window(step: &TypedOp) -> bool {
        step.is_spatial_window() && step.is_static()
    }

    /// Whether `op` may be removed where its identity rule holds: a null
    /// per-row parameter would have ended the row at it.
    pub(super) fn removable(op: &TypedOp) -> bool {
        op.is_static()
    }
}

/// One node's ops and what the planner knows about them.
pub(crate) struct Node<'a> {
    /// The ops its input has already been through, in order: those of the
    /// node it reads, after that node's own. A pass that asks what an op
    /// already reads does not stop at the node's edge, which sharing moves.
    pub upstream: &'a [crate::catalog::TypedOp],
    pub ops: &'a [crate::catalog::TypedOp],
    /// `ops.len() + 1` states: entering each op, then the final one.
    pub states: &'a [State],
}

/// A node's ops after a node-scope pass, or `None` when nothing changes.
pub(crate) fn rewritten(
    pass: LogicalPass,
    node: &Node<'_>,
) -> Result<Option<Vec<crate::catalog::TypedOp>>, String> {
    match pass {
        LogicalPass::CommonSubexpressionElimination => {
            Err("common-subexpression elimination rewrites the graph, not one node".into())
        }
        LogicalPass::IdentityElimination | LogicalPass::SpatialWindowPushdown => {
            Ok(run(pass, node)?.map(|order| order.iter().map(|&i| node.ops[i].clone()).collect()))
        }
        LogicalPass::NeighborhoodWindowPushdown => Ok(widen_windows(node)),
    }
}

/// Run a node-scope pass that keeps or reorders the ops it is given: the new
/// order, as indices into the old.
pub(crate) fn run(pass: LogicalPass, node: &Node<'_>) -> Result<Option<Vec<usize>>, String> {
    if node.states.len() != node.ops.len() + 1 {
        return Err(format!(
            "{} ops need {} boundary states, got {}",
            node.ops.len(),
            node.ops.len() + 1,
            node.states.len()
        ));
    }
    let order = match pass {
        LogicalPass::CommonSubexpressionElimination | LogicalPass::NeighborhoodWindowPushdown => {
            return Err(format!("{pass:?} is not a reordering of one node's ops"))
        }
        LogicalPass::IdentityElimination => eliminate_identities(node)?,
        LogicalPass::SpatialWindowPushdown => hoist_spatial_windows(node)?,
    };
    let unchanged = order.len() == node.ops.len() && order.iter().enumerate().all(|(i, &o)| i == o);
    Ok((!unchanged).then_some(order))
}

/// The ops that are not provable no-ops, in order.
///
/// Every planned fact is one: a declared size is checked where it is written
/// (`assert_shape`), and a declared dtype where the data is decoded.
fn eliminate_identities(node: &Node<'_>) -> Result<Vec<usize>, String> {
    let mut kept = Vec::with_capacity(node.ops.len());
    for i in 0..node.ops.len() {
        if !is_identity(node, i)? {
            kept.push(i);
        }
    }
    Ok(kept)
}

/// Whether op `i` is removable: its identity rule, evaluated against the
/// state entering it and the one it leaves. Any unknown keeps the op.
fn is_identity(node: &Node<'_>, i: usize) -> Result<bool, String> {
    let op = &node.ops[i];
    if !legal::removable(op) {
        return Ok(false);
    }
    let (entering, leaving) = (&node.states[i], &node.states[i + 1]);
    let preserves = |all_known: bool| {
        let input = crate::plan::input_dims(op, entering);
        let known = |dims: &Vec<Dim>| dims.iter().all(|d| d.known().is_some());
        (!all_known || input.as_ref().is_some_and(known)) && op.shape().preserves(input.as_deref())
    };
    Ok(match op.identity_rule() {
        IdentityRule::Never => false,
        IdentityRule::WhenDtypePreserved => {
            entering.dtype.is_concrete() && leaving.dtype == entering.dtype
        }
        IdentityRule::WhenShapePreserved => preserves(false),
        IdentityRule::WhenKnownShapePreserved => preserves(true),
    })
}

/// Each crop hoisted to the front of the pointwise run before it.
///
/// The run stops at the first op the window may not cross (its spatial rule
/// is not `Pointwise`, it may refuse a row for its size or its values
/// (`Refusal::OnContent`), it reads another node's buffer, which the window
/// would leave full-size, or it has a per-row parameter: its own input's
/// shape through `this`, which the window would shrink, or a column, whose
/// null ends the row where the op stands); an `assert_shape` is not
/// `Pointwise`, so a crop never moves across a declaration. A crop with a
/// per-row parameter stays where it is: through `this`, an earlier position
/// is another input shape (a pointwise op may still change the channel
/// count), and a column's null would end the row before the ops the crop
/// was moved ahead of. Two crops never contend — a crop is
/// itself not `Pointwise` — so, left to right, a crop's run is always the
/// tail of the order built so far.
fn hoist_spatial_windows(node: &Node<'_>) -> Result<Vec<usize>, String> {
    let steps = node.ops;
    let crossable = |step: &crate::catalog::TypedOp| legal::window_past(step) == WindowPast::Move;
    let mut order: Vec<usize> = Vec::with_capacity(steps.len());
    for (i, step) in steps.iter().enumerate() {
        if !legal::movable_window(step) {
            order.push(i);
            continue;
        }
        let mut j = i;
        while j > 0 && crossable(&steps[j - 1]) {
            j -= 1;
        }
        order.insert(j, i);
    }
    Ok(order)
}

/// Each window that follows a neighbourhood op taken before it instead,
/// grown by the op's radius: `[op, window]` becomes `[grown window, op,
/// window in the grown one]` (`ViewOp::dilated`), so the op reads the pixels
/// the window needs and no others.
///
/// The op must say how far it reads, as a literal
/// (`SpatialDependency::Neighborhood`), keep its input's shape, and read
/// nothing else (another node, or its own input's shape through `this`,
/// which the window would shrink). Neither the op nor the window has a
/// per-row parameter ([`legal`]): once a row's are known, the engine's
/// `row_window_pushdown` does the same.
///
/// A grown window that would keep everything an earlier window already let
/// through is not taken: the earlier one directly before the op, or before
/// the pointwise ops leading up to it, which is where
/// [`hoist_spatial_windows`] moves the window this pass puts there, in this
/// node or the ones its input came through (sharing puts a prefix two
/// branches have in common in a node of its own). That is what this pass's
/// own result looks like, so it is what stops it applying twice; a filter
/// between two windows the user wrote is still narrowed.
///
/// Applied until the node stops changing, so a window crosses a whole run
/// of filters in one pass: each application moves it past one.
fn widen_windows(node: &Node<'_>) -> Option<Vec<crate::catalog::TypedOp>> {
    let mut ops = widen_windows_once(node.upstream, node.ops)?;
    while let Some(again) = widen_windows_once(node.upstream, &ops) {
        ops = again;
    }
    Some(ops)
}

fn widen_windows_once(
    upstream: &[crate::catalog::TypedOp],
    written: &[crate::catalog::TypedOp],
) -> Option<Vec<crate::catalog::TypedOp>> {
    let reach = |step: &crate::catalog::TypedOp| match legal::window_past(step) {
        WindowPast::Dilate(radius) => Some(radius),
        WindowPast::Move | WindowPast::Stop => None,
    };
    let mut ops: Vec<crate::catalog::TypedOp> = Vec::with_capacity(written.len() + 2);
    let mut changed = false;
    for step in written {
        // The window the op already reads, if it reads one.
        let earlier = ops.split_last().and_then(|(_, before)| {
            upstream
                .iter()
                .chain(before)
                .rev()
                .find(|op| legal::window_past(op) != WindowPast::Move)
                .filter(|op| op.is_spatial_window())
        });
        let grown = ops
            .last()
            .and_then(reach)
            .filter(|_| legal::movable_window(step))
            .and_then(|radius| step.dilated_window(radius))
            .filter(|(before, _)| !earlier.is_some_and(|earlier| before.keeps_all_of(earlier)));
        match grown {
            Some((before, after)) => {
                let op = ops.pop().expect("an op precedes the window");
                ops.extend([before, op, after]);
                changed = true;
            }
            None => ops.push(step.clone()),
        }
    }
    changed.then_some(ops)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use view_buffer::SpatialDependency;

    fn image(h: usize, w: usize) -> State {
        State::new(
            view_buffer::ops::Domain::Buffer,
            view_buffer::PlannedDType::Known(view_buffer::DType::U8),
            crate::plan::PlannedShape::Ranked(vec![Some(h), Some(w), Some(3)]),
        )
    }

    fn ops(values: &[serde_json::Value]) -> Vec<crate::catalog::TypedOp> {
        values
            .iter()
            .map(|v| serde_json::from_value(v.clone()).unwrap())
            .collect()
    }

    fn node<'a>(ops: &'a [crate::catalog::TypedOp], states: &'a [State]) -> Node<'a> {
        Node {
            upstream: &[],
            ops,
            states,
        }
    }

    const CROP: fn() -> serde_json::Value =
        || json!({"op": "crop", "top": 1, "left": 1, "height": 2, "width": 2});

    #[test]
    fn a_zero_pad_and_a_full_frame_crop_are_eliminated() {
        let o = ops(&[
            json!({"op": "pad", "top": 0, "bottom": 0, "left": 0, "right": 0, "value": 0, "mode": "constant"}),
            json!({"op": "crop", "top": 0, "left": 0, "height": 4, "width": 5}),
            json!({"op": "grayscale"}),
        ]);
        let s = [image(4, 5), image(4, 5), image(4, 5), image(4, 5)];
        let order = run(LogicalPass::IdentityElimination, &node(&o, &s)).unwrap();
        assert_eq!(order, Some(vec![2]));
    }

    /// A resize to the size its input has is its input, but refuses one of
    /// more than four channels: it goes only where the plan knows the count.
    #[test]
    fn a_same_size_resize_is_eliminated_where_every_size_is_known() {
        let o = ops(&[
            json!({"op": "resize", "height": 4, "width": 5, "filter": "lanczos3"}),
            json!({"op": "letterbox", "height": 4, "width": 5, "value": 0.0, "filter": "bilinear"}),
            json!({"op": "resize_max", "max_size": 5, "filter": "area"}),
        ]);
        let eliminated = |channels: Option<usize>| {
            let state = State::new(
                view_buffer::ops::Domain::Buffer,
                view_buffer::PlannedDType::Known(view_buffer::DType::U8),
                crate::plan::PlannedShape::Ranked(vec![Some(4), Some(5), channels]),
            );
            let s = vec![state; 4];
            run(LogicalPass::IdentityElimination, &node(&o, &s)).unwrap()
        };
        assert_eq!(eliminated(Some(3)), Some(vec![]));
        assert_eq!(eliminated(None), None);
        // To another size it resamples.
        let s = [image(4, 6), image(4, 5)];
        let order = run(LogicalPass::IdentityElimination, &node(&o[..1], &s)).unwrap();
        assert_eq!(order, None);
    }

    #[test]
    fn a_partial_crop_or_an_assertion_is_kept() {
        let o = ops(&[CROP()]);
        let s = [image(4, 5), image(2, 2)];
        assert_eq!(
            run(LogicalPass::IdentityElimination, &node(&o, &s)).unwrap(),
            None
        );
        // An assertion checks every row, so it never goes, even when the
        // plan already knows it holds.
        let o = ops(&[json!({"op": "assert_shape", "dims": [4, 5], "exact": false})]);
        let s = [image(4, 5), image(4, 5)];
        assert_eq!(
            run(LogicalPass::IdentityElimination, &node(&o, &s)).unwrap(),
            None
        );
    }

    #[test]
    fn a_crop_hoists_past_pointwise_ops_but_not_a_barrier() {
        let o = ops(&[
            json!({"op": "blur", "sigma": 1.0}),
            json!({"op": "grayscale"}),
            json!({"op": "invert"}),
            CROP(),
        ]);
        let s = vec![image(4, 5); 5];
        let order = run(LogicalPass::SpatialWindowPushdown, &node(&o, &s)).unwrap();
        // blur is a neighbourhood op: the crop stops after it.
        assert_eq!(order, Some(vec![0, 3, 1, 2]));
    }

    /// The ops a node becomes under the neighbourhood pushdown, on the wire.
    fn widened(values: &[serde_json::Value]) -> Option<Vec<serde_json::Value>> {
        let o = ops(values);
        let s = vec![image(40, 50); o.len() + 1];
        rewritten(LogicalPass::NeighborhoodWindowPushdown, &node(&o, &s))
            .unwrap()
            .map(|ops| ops.iter().map(crate::plan::wire).collect())
    }

    #[test]
    fn a_crop_is_taken_before_a_filter_grown_by_its_reach() {
        // blur(1.0) reads ceil(3 sigma) = 3 pixels out.
        let got = widened(&[
            json!({"op": "blur", "sigma": 1.0}),
            json!({"op": "crop", "top": 10, "left": 2, "height": 4, "width": 6}),
        ])
        .unwrap();
        assert_eq!(
            got,
            [
                // The window as written, read 3 further out on every side.
                json!({"op": "crop_halo", "top": 10, "left": 2, "height": 4, "width": 6, "clip": false, "halo": 3}),
                json!({"op": "blur", "sigma": 1.0}),
                // Where the window lies in what was kept: 3 rows down, and 2
                // columns in (the halo is cut at column 0).
                json!({"op": "crop", "top": 3, "left": 2, "height": 4, "width": 6}),
            ]
        );
    }

    #[test]
    fn the_pushdown_leaves_what_it_made_and_what_it_cannot_prove() {
        let crop = json!({"op": "crop", "top": 10, "left": 2, "height": 4, "width": 6});
        // Its own result: the grown window would keep all the first kept.
        let once = widened(&[json!({"op": "blur", "sigma": 1.0}), crop.clone()]).unwrap();
        assert_eq!(widened(&once), None);
        // So does a second window the user wrote, where it is that wide.
        assert_eq!(
            widened(&[
                json!({"op": "crop", "top": 0, "left": 0, "height": 12, "width": 12}),
                json!({"op": "blur", "sigma": 1.0}),
                json!({"op": "crop", "top": 3, "left": 3, "height": 6, "width": 6}),
            ]),
            None
        );
        for kept in [
            // A reach known only per row.
            vec![json!({"op": "blur", "sigma": {"$slot": 0}}), crop.clone()],
            // An op with no bounded reach.
            vec![
                json!({"op": "canny", "low_threshold": 50.0, "high_threshold": 150.0}),
                crop.clone(),
            ],
            // A window placed per row.
            vec![
                json!({"op": "blur", "sigma": 1.0}),
                json!({"op": "crop", "top": {"$slot": 0}, "left": 0, "height": 4, "width": 6}),
            ],
            // A padded crop fills outside the image, which the filter would
            // read as data.
            vec![
                json!({"op": "blur", "sigma": 1.0}),
                json!({"op": "crop_pad", "top": -2, "left": 0, "height": 4, "width": 6, "value": 0.0}),
            ],
        ] {
            assert_eq!(widened(&kept), None, "{kept:?}");
        }
    }

    /// The window this pass puts before a filter is hoisted further by the
    /// pointwise pushdown; the filter still counts as reading a window, or
    /// the two passes would feed each other for ever.
    #[test]
    fn the_two_pushdowns_settle_together() {
        let mut o = ops(&[
            json!({"op": "grayscale"}),
            json!({"op": "blur", "sigma": 1.0}),
            json!({"op": "crop", "top": 10, "left": 10, "height": 4, "width": 6}),
        ]);
        let mut rounds = 0;
        loop {
            let before = o.clone();
            for pass in [
                LogicalPass::SpatialWindowPushdown,
                LogicalPass::NeighborhoodWindowPushdown,
            ] {
                let s = vec![image(40, 50); o.len() + 1];
                if let Some(next) = rewritten(pass, &node(&o, &s)).unwrap() {
                    o = next;
                }
            }
            if o == before {
                break;
            }
            rounds += 1;
            assert!(rounds < 5, "still changing: {o:?}");
        }
        let names: Vec<&str> = o.iter().map(crate::catalog::TypedOp::name).collect();
        assert_eq!(names, ["crop_halo", "grayscale", "blur", "crop"]);
    }

    /// A filter between two windows the user wrote reads only what the
    /// second needs of the first.
    #[test]
    fn a_filter_between_two_windows_is_narrowed() {
        let got = widened(&[
            json!({"op": "crop", "top": 2, "left": 2, "height": 30, "width": 30}),
            json!({"op": "grayscale"}),
            json!({"op": "blur", "sigma": 1.0}),
            json!({"op": "crop", "top": 10, "left": 12, "height": 4, "width": 6}),
        ])
        .unwrap();
        assert_eq!(
            got[1..],
            [
                json!({"op": "grayscale", "keepdims": true}),
                json!({"op": "crop_halo", "top": 10, "left": 12, "height": 4, "width": 6, "clip": false, "halo": 3}),
                json!({"op": "blur", "sigma": 1.0}),
                json!({"op": "crop", "top": 3, "left": 3, "height": 4, "width": 6}),
            ]
        );
        assert_eq!(widened(&got), None);
    }

    #[test]
    fn a_window_crosses_each_filter_of_a_chain_in_turn() {
        let mut o = ops(&[
            json!({"op": "blur", "sigma": 1.0}),
            json!({"op": "erode", "ksize": 3, "iterations": 2, "footprint": "square"}),
            json!({"op": "crop", "top": 10, "left": 10, "height": 4, "width": 6}),
        ]);
        // Each application moves the window past one more filter.
        for _ in 0..4 {
            let s = vec![image(40, 50); o.len() + 1];
            match rewritten(LogicalPass::NeighborhoodWindowPushdown, &node(&o, &s)).unwrap() {
                Some(next) => o = next,
                None => break,
            }
        }
        let names: Vec<&str> = o.iter().map(crate::catalog::TypedOp::name).collect();
        assert_eq!(names, ["crop_halo", "blur", "crop_clip", "erode", "crop"]);
        // The first window reaches blur's 3 and erode's 2 further out.
        assert_eq!(
            crate::plan::wire(&o[0]),
            json!({"op": "crop_halo", "top": 10, "left": 10, "height": 4, "width": 6, "clip": false, "halo": 5})
        );
    }

    #[test]
    fn a_crop_does_not_cross_an_op_reading_another_node_or_an_assertion() {
        let o = ops(&[json!({"op": "add", "other": "n0"}), CROP()]);
        let s = vec![image(4, 5); 3];
        assert_eq!(
            run(LogicalPass::SpatialWindowPushdown, &node(&o, &s)).unwrap(),
            None
        );
        let o = ops(&[
            json!({"op": "invert"}),
            json!({"op": "assert_shape", "dims": [4, 5], "exact": false}),
            CROP(),
        ]);
        let s = vec![image(4, 5); 4];
        assert_eq!(
            run(LogicalPass::SpatialWindowPushdown, &node(&o, &s)).unwrap(),
            None
        );
    }

    /// The committed pass catalogue is what `scripts/gen_ops.py` generates
    /// `OptFlags` from. Regenerate with `POLARS_CV_BLESS=1 cargo test -p
    /// polars-cv catalog_matches`.
    #[test]
    fn pass_catalog_matches_the_committed_file() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/golden/pass_catalog.json"
        );
        let current = pass_catalog_json();
        if std::env::var_os("POLARS_CV_BLESS").is_some() {
            std::fs::write(path, &current).unwrap();
        }
        let committed = std::fs::read_to_string(path).unwrap_or_default();
        assert!(
            committed == current,
            "tests/golden/pass_catalog.json is stale; regenerate with \
             POLARS_CV_BLESS=1 cargo test -p polars-cv catalog_matches, then \
             python scripts/gen_ops.py"
        );
    }

    /// An op with a per-row parameter is never removed, whether the verdict
    /// reads that parameter or not (a pad's fill behind zero amounts): a
    /// null in its column ends the row at the op.
    #[test]
    fn a_per_row_parameter_keeps_an_identity() {
        let pad = |top: serde_json::Value, value: serde_json::Value| json!({"op": "pad", "top": top, "bottom": 0, "left": 0, "right": 0, "value": value, "mode": "constant"});
        let s = [image(4, 5), image(4, 5)];
        let eliminated = |op: serde_json::Value| {
            let o = ops(&[op]);
            run(LogicalPass::IdentityElimination, &node(&o, &s)).unwrap() == Some(vec![])
        };
        assert!(!eliminated(pad(json!({"$slot": 0}), json!(0.0))));
        assert!(!eliminated(pad(json!(0), json!({"$slot": 0}))));
        assert!(eliminated(pad(json!(0), json!(0.0))));
        // A crop is a candidate only at a literal (0, 0) origin.
        let crop = |top: serde_json::Value, left: serde_json::Value| json!({"op": "crop", "top": top, "left": left, "height": 4, "width": 5});
        assert!(eliminated(crop(json!(0), json!(0))));
        assert!(!eliminated(crop(json!(1), json!(0))));
        assert!(!eliminated(crop(json!(0), json!(1))));
        assert!(!eliminated(crop(json!({"$slot": 0}), json!(0))));
        assert!(!eliminated(crop(json!(0), json!({"$slot": 0}))));
    }

    /// The spatial rule of one representative op per class, through the typed
    /// op's resolution (what the pushdown reads).
    #[test]
    fn representative_ops_have_their_true_spatial_rule() {
        let rule = |op: serde_json::Value| -> String {
            match serde_json::from_value::<crate::catalog::TypedOp>(op)
                .unwrap()
                .spatial_dependency()
            {
                SpatialDependency::Pointwise => "pointwise".into(),
                SpatialDependency::Neighborhood(support) => match support.radius.known() {
                    Some(radius) => format!("neighborhood:{radius}"),
                    None => "neighborhood:per-row".into(),
                },
                SpatialDependency::Global => "global".into(),
                SpatialDependency::Geometric(_) => "geometric".into(),
            }
        };
        let cases = [
            (json!({"op": "cast", "dtype": "f32"}), "pointwise"),
            (json!({"op": "invert"}), "pointwise"),
            (json!({"op": "grayscale"}), "pointwise"),
            (json!({"op": "threshold", "value": 128.0}), "pointwise"),
            (
                json!({"op": "convolve2d", "kernel": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], "normalize": false, "border": "replicate"}),
                "neighborhood:1",
            ),
            // ceil(3 * sigma)
            (json!({"op": "blur", "sigma": 1.0}), "neighborhood:3"),
            (json!({"op": "blur", "sigma": 2.0}), "neighborhood:6"),
            (json!({"op": "adjust_contrast", "factor": 1.5}), "global"),
            (json!({"op": "equalize_histogram"}), "global"),
            // Hysteresis links edges non-locally.
            (
                json!({"op": "canny", "low_threshold": 50.0, "high_threshold": 150.0}),
                "global",
            ),
            (
                json!({"op": "perceptual_hash", "algorithm": "perceptual", "hash_size": 64}),
                "global",
            ),
            (json!({"op": "reduce", "reduction": "sum"}), "global"),
            (
                json!({"op": "resize", "height": 8, "width": 8, "filter": "bilinear"}),
                "geometric",
            ),
            (
                json!({"op": "rotate", "angle": 30.0, "expand": false, "interpolation": "nearest", "border_value": 0.0}),
                "geometric",
            ),
            (
                json!({"op": "pad", "top": 1, "bottom": 0, "left": 0, "right": 0, "value": 0.0, "mode": "constant"}),
                "geometric",
            ),
            (CROP(), "geometric"),
            (json!({"op": "flip", "axes": [0]}), "geometric"),
            (json!({"op": "transpose", "axes": [1, 0, 2]}), "geometric"),
        ];
        for (op, expected) in cases {
            assert_eq!(rule(op.clone()), expected, "{op}");
        }
    }
}
