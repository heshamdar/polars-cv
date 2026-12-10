//! The logical optimisation of a graph as written: common-subexpression
//! elimination ([`share`](super::share)) and the node-scope passes
//! ([`passes`](crate::passes)), repeated until a round changes nothing.
//!
//! The passes feed each other: a node pass can make two nodes equal (a no-op
//! removed, a crop moved) that sharing then merges, and fusion gives the node
//! passes longer runs to work on. Each pass only removes or moves ops, or
//! merges nodes, so that is a few rounds, more for a longer graph (a window
//! moved past a filter and then past the pointwise ops before it takes a
//! round for each such group); a graph still changing after [`max_rounds`]
//! is a pass that does not settle, and is refused.

use std::collections::{HashMap, HashSet};

use super::share::{share, Run};
use super::types::{GraphNode, NodeInput};
use crate::passes::LogicalPass;
use crate::plan::{Refs, State};

/// The rounds `graph` may take: a few, and two for each op it holds.
fn max_rounds(graph: &Nodes) -> usize {
    16 + 2 * graph
        .nodes
        .iter()
        .map(|(_, node)| node.ops.len())
        .sum::<usize>()
}

/// A graph's nodes, in order, and the node each output reads.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Nodes {
    pub(crate) nodes: Vec<(String, GraphNode)>,
    pub(crate) outputs: Vec<String>,
}

/// `written` with `passes` applied: an equivalent graph, every output in its
/// written position, and every op [`bound`](crate::plan::bound) over the
/// state it enters.
pub(crate) fn optimize(written: Nodes, passes: &[LogicalPass]) -> Result<Nodes, String> {
    let mut graph = without_unread(written)?;
    let rounds = max_rounds(&graph);
    for _ in 0..rounds {
        // As printed: a NaN parameter is unequal to itself.
        let before = format!("{graph:?}");
        for &pass in passes {
            if pass == LogicalPass::CommonSubexpressionElimination {
                // Compared as the rules read them, each `this` the plan
                // decides a literal; rebuilt from the ops as written.
                let states = planned(&graph)?;
                let commutes = commuting(&graph, &states)?;
                let runs = share(&bound(&graph, &states)?, &graph.outputs, &|n, i| {
                    commutes[n][i]
                })?;
                graph = rebuilt(&graph, &runs)?;
            } else {
                run_node_pass(&mut graph, pass)?;
            }
        }
        if format!("{graph:?}") == before {
            return Ok(Nodes {
                nodes: bound(&graph, &planned(&graph)?)?,
                outputs: graph.outputs,
            });
        }
    }
    Err(format!(
        "the logical passes did not settle in {rounds} rounds"
    ))
}

/// Only the nodes some output reads, directly or through others. Not an
/// optimisation: execution runs only what the outputs reach.
fn without_unread(graph: Nodes) -> Result<Nodes, String> {
    let index: HashMap<&str, &GraphNode> = graph
        .nodes
        .iter()
        .map(|(id, node)| (id.as_str(), node))
        .collect();
    let mut reached: HashSet<String> = HashSet::new();
    let mut stack: Vec<&str> = graph.outputs.iter().map(String::as_str).collect();
    while let Some(id) = stack.pop() {
        if reached.insert(id.to_string()) {
            let node = index
                .get(id)
                .ok_or_else(|| format!("node '{id}' is not in the graph"))?;
            stack.extend(node.dependencies());
        }
    }
    Ok(Nodes {
        nodes: graph
            .nodes
            .iter()
            .filter(|(id, _)| reached.contains(id))
            .cloned()
            .collect(),
        outputs: graph.outputs,
    })
}

/// One node per run: its ops in order, each node they read under the id of
/// the run that now computes it. Roots come first, in their decodes' written
/// order: the first column is the plugin's first input, which names the
/// output.
fn rebuilt(graph: &Nodes, runs: &[Run]) -> Result<Nodes, String> {
    let old: HashMap<&str, &GraphNode> = graph
        .nodes
        .iter()
        .map(|(id, node)| (id.as_str(), node))
        .collect();
    // A run computing what a written node did keeps that node's id; any
    // other takes one no run holds (an earlier round's `_cse_` id is a
    // written node's by now).
    let kept: HashSet<&str> = runs
        .iter()
        .filter_map(|run| run.computes.first().map(String::as_str))
        .collect();
    let mut fresh = (0..)
        .map(|i| format!("_cse_{i}"))
        .filter(|id| !kept.contains(id.as_str()));
    let ids: Vec<String> = runs
        .iter()
        .map(|run| match run.computes.first() {
            Some(id) => id.clone(),
            None => fresh.next().expect("the ids do not run out"),
        })
        .collect();
    if ids.iter().collect::<HashSet<_>>().len() != ids.len() {
        return Err("two shared nodes took one id".into());
    }
    let renamed: HashMap<&str, &str> = runs
        .iter()
        .zip(&ids)
        .flat_map(|(run, id)| run.computes.iter().map(move |n| (n.as_str(), id.as_str())))
        .collect();
    let now = |id: &str| {
        renamed
            .get(id)
            .map(|id| (*id).to_string())
            .ok_or_else(|| format!("node '{id}' is read and no shared node computes it"))
    };
    let mut nodes: Vec<(usize, String, GraphNode)> = Vec::with_capacity(runs.len());
    for (run, id) in runs.iter().zip(&ids) {
        let input = match run.input {
            Some(input) => NodeInput::Node(ids[input].clone()),
            None => old[run.first.as_str()].input.clone(),
        };
        let mut ops = Vec::with_capacity(run.ops.len());
        for (node, position) in &run.ops {
            let mut op = old[node.as_str()].ops[*position].clone();
            for operand in op.operands_mut() {
                operand.0 = now(&operand.0)?;
            }
            ops.push(op);
        }
        nodes.push((run.rank, id.clone(), GraphNode { input, ops }));
    }
    nodes.sort_by_key(|(rank, _, _)| *rank);
    Ok(Nodes {
        nodes: nodes.into_iter().map(|(_, id, node)| (id, node)).collect(),
        outputs: graph
            .outputs
            .iter()
            .map(|id| now(id))
            .collect::<Result<_, _>>()?,
    })
}

/// The nodes with each op bound over the state it enters.
fn bound(graph: &Nodes, states: &[Vec<State>]) -> Result<Vec<(String, GraphNode)>, String> {
    graph
        .nodes
        .iter()
        .zip(states)
        .map(|((id, node), states)| {
            let ops = node
                .ops
                .iter()
                .zip(states)
                .map(|(op, entering)| crate::plan::bound(op, entering).map(|op| op.into_owned()))
                .collect::<Result<_, _>>()
                .map_err(|e| format!("node '{id}': {e}"))?;
            let input = node.input.clone();
            Ok((id.clone(), GraphNode { input, ops }))
        })
        .collect()
}

/// For each op of each node: whether it is a binary op that commutes over
/// the dtypes the plan gives its input and its operand
/// (`BinaryOp::commutative`), the two being of one domain: the result takes
/// its input's, so a vector and a buffer exchanged are two different values.
fn commuting(graph: &Nodes, states: &[Vec<State>]) -> Result<Vec<Vec<bool>>, String> {
    use crate::catalog::graph::Role;
    use crate::graph::step::GraphStep;
    use view_buffer::PlannedDType;
    let index: HashMap<&str, usize> = graph
        .nodes
        .iter()
        .enumerate()
        .map(|(i, (id, _))| (id.as_str(), i))
        .collect();
    let known = |state: &State| match state.dtype {
        PlannedDType::Known(dtype) => Some(dtype),
        PlannedDType::SomeFloat | PlannedDType::Unknown => None,
    };
    graph
        .nodes
        .iter()
        .zip(states)
        .map(|((_, node), boundaries)| {
            node.ops
                .iter()
                .zip(boundaries)
                .map(|(op, entering)| {
                    let GraphStep::Graph(op) = op else {
                        return Ok(false);
                    };
                    let Role::Binary(kind, other) = op.role() else {
                        return Ok(false);
                    };
                    let other = index
                        .get(other.0.as_str())
                        .and_then(|&n| states[n].last())
                        .ok_or_else(|| format!("node '{}' is not in the graph", other.0))?;
                    let common = known(entering).zip(known(other)).map(|(l, r)| l.promote(r));
                    Ok(entering.domain == other.domain && kind.commutative(common))
                })
                .collect()
        })
        .collect()
}

/// Apply `pass` to every node: the ops the pass answers with.
fn run_node_pass(graph: &mut Nodes, pass: LogicalPass) -> Result<(), String> {
    let states = planned(graph)?;
    let upstream = upstream_ops(graph);
    for (((_, node), states), upstream) in graph.nodes.iter_mut().zip(&states).zip(&upstream) {
        let view = crate::passes::Node {
            upstream,
            ops: &node.ops,
            states,
        };
        if let Some(ops) = crate::passes::rewritten(pass, &view)? {
            node.ops = ops;
        }
    }
    Ok(())
}

/// For each node, the ops its input has been through before it, in order:
/// those of every node on the way from its root (`passes::Node::upstream`).
fn upstream_ops(graph: &Nodes) -> Vec<Vec<crate::catalog::TypedOp>> {
    let index: HashMap<&str, &GraphNode> = graph
        .nodes
        .iter()
        .map(|(id, node)| (id.as_str(), node))
        .collect();
    graph
        .nodes
        .iter()
        .map(|(_, node)| {
            let mut chain: Vec<&GraphNode> = Vec::new();
            let mut input = &node.input;
            // `planned` has refused a cycle; the length bounds the walk anyway.
            while let (NodeInput::Node(id), true) = (input, chain.len() < graph.nodes.len()) {
                let Some(above) = index.get(id.as_str()) else {
                    break;
                };
                chain.push(above);
                input = &above.input;
            }
            chain
                .iter()
                .rev()
                .flat_map(|above| above.ops.iter().cloned())
                .collect()
        })
        .collect()
}

/// Each node's boundary states (entering each op, then the final one), as
/// the plan makes them before any column is seen.
fn planned(graph: &Nodes) -> Result<Vec<Vec<State>>, String> {
    let index: HashMap<&str, usize> = graph
        .nodes
        .iter()
        .enumerate()
        .map(|(i, (id, _))| (id.as_str(), i))
        .collect();
    let mut states: Vec<Option<Vec<State>>> = vec![None; graph.nodes.len()];
    let mut finals = Refs::new();
    fn plan(
        n: usize,
        graph: &Nodes,
        index: &HashMap<&str, usize>,
        states: &mut Vec<Option<Vec<State>>>,
        finals: &mut Refs,
        open: &mut Vec<usize>,
    ) -> Result<(), String> {
        if states[n].is_some() {
            return Ok(());
        }
        let (id, node) = &graph.nodes[n];
        if open.contains(&n) {
            return Err(format!("Cycle detected in graph at node '{id}'"));
        }
        open.push(n);
        for dependency in node.dependencies() {
            let d = *index
                .get(dependency)
                .ok_or_else(|| format!("node '{dependency}' is not in the graph"))?;
            plan(d, graph, index, states, finals, open)?;
        }
        open.pop();
        let mut state = match &node.input {
            NodeInput::Decode { source, .. } => crate::plan::source_state(source),
            NodeInput::Node(up) => finals[up].clone(),
        };
        let mut boundaries = vec![state.clone()];
        for op in &node.ops {
            state =
                crate::plan::step(op, &state, finals).map_err(|e| format!("node '{id}': {e}"))?;
            boundaries.push(state.clone());
        }
        finals.insert(id.clone(), state);
        states[n] = Some(boundaries);
        Ok(())
    }
    let mut open = Vec::new();
    for n in 0..graph.nodes.len() {
        plan(n, graph, &index, &mut states, &mut finals, &mut open)?;
    }
    Ok(states.into_iter().flatten().collect())
}

/// An optimized graph as the plugin is given it: nodes named by position
/// (`n0`, `n1`, ...), and the plugin inputs renumbered to the ones it still
/// reads.
///
/// Ids and input positions carry nothing from how the graph was built or
/// what the passes removed, so the same pipeline built twice is the same
/// JSON: what polars' own CSE compares, and the compiled-graph cache's key.
#[derive(Debug, serde::Serialize)]
pub(crate) struct Physical {
    /// Each node on the wire (`{"input": ..., "ops": [...]}`), by id.
    nodes: serde_json::Map<String, serde_json::Value>,
    /// The node each written output reads, in the outputs' order.
    outputs: Vec<String>,
    /// The written input each plugin input is: every decoded column, in
    /// node order, then every expression parameter, in the order the ops
    /// name them.
    inputs: Vec<usize>,
}

impl Physical {
    pub(crate) fn of(graph: &Nodes) -> Result<Physical, String> {
        let wire_id: HashMap<&str, String> = graph
            .nodes
            .iter()
            .enumerate()
            .map(|(i, (id, _))| (id.as_str(), format!("n{i}")))
            .collect();
        let named = |id: &str| {
            wire_id
                .get(id)
                .cloned()
                .ok_or_else(|| format!("node '{id}' is not in the graph"))
        };
        let mut nodes: Vec<GraphNode> = Vec::with_capacity(graph.nodes.len());
        let mut inputs: Vec<usize> = Vec::new();
        for (_, node) in &graph.nodes {
            let mut node = node.clone();
            match &mut node.input {
                NodeInput::Decode { column, .. } => {
                    if !inputs.contains(column) {
                        inputs.push(*column);
                    }
                }
                NodeInput::Node(up) => *up = named(up)?,
            }
            for op in &mut node.ops {
                for operand in op.operands_mut() {
                    operand.0 = named(&operand.0)?;
                }
            }
            nodes.push(node);
        }
        let mut wire: Vec<serde_json::Value> = nodes
            .iter()
            .map(|node| {
                let ops: Vec<_> = node.ops.iter().map(crate::plan::wire).collect();
                serde_json::json!({"input": crate::plan::wire(&node.input), "ops": ops})
            })
            .collect();
        for node in &wire {
            slots_of(node, &mut inputs);
        }
        let width = inputs.iter().max().map_or(0, |max| max + 1);
        let mut position = vec![usize::MAX; width];
        for (now, &written) in inputs.iter().enumerate() {
            position[written] = now;
        }
        for (value, node) in wire.iter_mut().zip(&nodes) {
            crate::plan::remap_slots(value, &position)?;
            if let NodeInput::Decode { column, .. } = &node.input {
                value["input"]["decode"]["column"] = position[*column].into();
            }
        }
        Ok(Physical {
            nodes: wire
                .into_iter()
                .enumerate()
                .map(|(i, node)| (format!("n{i}"), node))
                .collect(),
            outputs: graph
                .outputs
                .iter()
                .map(|id| named(id))
                .collect::<Result<_, _>>()?,
            inputs,
        })
    }
}

/// Every slot `value` names, added to `found` in the order met.
fn slots_of(value: &serde_json::Value, found: &mut Vec<usize>) {
    use crate::catalog::param::SLOT_KEY;
    use serde_json::Value;
    match value {
        Value::Object(obj) if obj.len() == 1 && obj.contains_key(SLOT_KEY) => {
            if let Some(slot) = obj[SLOT_KEY].as_u64().and_then(|i| usize::try_from(i).ok()) {
                if !found.contains(&slot) {
                    found.push(slot);
                }
            }
        }
        Value::Object(obj) => obj.values().for_each(|v| slots_of(v, found)),
        Value::Array(items) => items.iter().for_each(|v| slots_of(v, found)),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::share::Written;

    const DECODE: &str = r#"{"decode": {"column": 0, "source": {"format": "image_bytes"}}}"#;

    fn optimized(nodes: &str, outputs: &str, passes: &[LogicalPass]) -> Result<Nodes, String> {
        let written: Written =
            crate::wire::from_str(&format!(r#"{{"nodes": {nodes}, "outputs": {outputs}}}"#))
                .unwrap();
        optimize(
            Nodes {
                nodes: written.nodes,
                outputs: written.outputs,
            },
            passes,
        )
    }

    fn all() -> Vec<LogicalPass> {
        LogicalPass::NAMED.iter().map(|(_, pass)| *pass).collect()
    }

    fn names(node: &GraphNode) -> Vec<&'static str> {
        node.ops.iter().map(crate::catalog::TypedOp::name).collect()
    }

    /// A no-op removed by a node pass makes two nodes equal, which the next
    /// round shares: the passes repeat until nothing changes.
    #[test]
    fn a_node_pass_exposes_sharing() {
        let cast = r#"{"op": "cast", "dtype": "u8"}"#;
        let got = optimized(
            &format!(
                r#"[["a", {{"input": {DECODE}, "ops": [{cast}, {cast}, {{"op": "grayscale"}}]}}],
                    ["b", {{"input": {DECODE}, "ops": [{cast}, {{"op": "grayscale"}}]}}]]"#
            ),
            r#"["a", "b"]"#,
            &all(),
        )
        .unwrap();
        assert_eq!(got.nodes.len(), 1);
        assert_eq!(names(&got.nodes[0].1), ["cast", "grayscale"]);
        assert_eq!(got.outputs, ["a", "a"]);
    }

    /// With every pass off the reachable nodes are kept as written.
    #[test]
    fn no_pass_keeps_the_nodes_and_drops_the_unread() {
        let node = format!(r#"{{"input": {DECODE}, "ops": [{{"op": "grayscale"}}]}}"#);
        let got = optimized(
            &format!(r#"[["a", {node}], ["b", {node}], ["c", {node}]]"#),
            r#"["a", "b"]"#,
            &[],
        )
        .unwrap();
        let ids: Vec<&str> = got.nodes.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(ids, ["a", "b"]);
    }

    /// A NaN parameter is unequal to itself; the loop still settles, and two
    /// ops holding one are still one value.
    #[test]
    fn a_nan_parameter_settles_and_shares() {
        let sample = crate::catalog::TypedOp::samples()
            .into_iter()
            .find(|op| op.name() == "pad")
            .expect("pad is in the catalogue");
        let mut pad = crate::plan::wire(&sample);
        pad["value"] = serde_json::json!("nan");
        let node = format!(r#"{{"input": {DECODE}, "ops": [{pad}]}}"#);
        let got = optimized(
            &format!(r#"[["a", {node}], ["b", {node}]]"#),
            r#"["a", "b"]"#,
            &all(),
        )
        .unwrap();
        assert!(format!("{:?}", got.nodes[0].1.ops).contains("NaN"));
        assert_eq!(got.nodes.len(), 1);
    }
}
