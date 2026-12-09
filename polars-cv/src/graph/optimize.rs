//! The logical optimisation of a graph as written: common-subexpression
//! elimination ([`share`](super::share)) and the node-scope passes
//! ([`passes`](crate::passes)), repeated until a round changes nothing.
//!
//! The passes feed each other: a node pass can make two nodes equal (a no-op
//! removed, a crop moved) that sharing then merges, and fusion gives the node
//! passes longer runs to work on. Each pass only removes or moves ops, or
//! merges nodes, so that is a few rounds; a graph still changing after
//! [`MAX_ROUNDS`] is a pass that does not settle, and is refused.

use std::collections::{HashMap, HashSet};

use super::share::{share, Run};
use super::types::{GraphNode, NodeInput};
use crate::passes::LogicalPass;
use crate::plan::{Refs, State};

const MAX_ROUNDS: usize = 16;

/// Which logical passes run.
#[derive(Debug, Clone, Default)]
pub(crate) struct Passes {
    /// Common-subexpression elimination.
    pub(crate) share: bool,
    /// The node-scope passes, in the order they apply.
    pub(crate) node: Vec<LogicalPass>,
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
pub(crate) fn optimize(written: Nodes, passes: &Passes) -> Result<Nodes, String> {
    let mut graph = without_unread(written)?;
    for _ in 0..MAX_ROUNDS {
        // As printed: a NaN parameter is unequal to itself.
        let before = format!("{graph:?}");
        if passes.share {
            // Compared as the rules read them, each `this` the plan decides
            // a literal; rebuilt from the ops as written.
            let runs = share(&bound(&graph)?, &graph.outputs)?;
            graph = rebuilt(&graph, &runs)?;
        }
        for &pass in &passes.node {
            run_node_pass(&mut graph, pass)?;
        }
        if format!("{graph:?}") == before {
            return Ok(Nodes {
                nodes: bound(&graph)?,
                outputs: graph.outputs,
            });
        }
    }
    Err(format!(
        "the logical passes did not settle in {MAX_ROUNDS} rounds"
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
    // A run computing what a written node did keeps that node's id.
    let ids: Vec<String> = runs
        .iter()
        .enumerate()
        .map(|(i, run)| run.computes.first().cloned().unwrap_or(format!("_cse_{i}")))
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
fn bound(graph: &Nodes) -> Result<Vec<(String, GraphNode)>, String> {
    let states = planned(graph)?;
    graph
        .nodes
        .iter()
        .zip(&states)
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

/// Apply `pass` to every node: its kept ops, in the order the pass gives.
fn run_node_pass(graph: &mut Nodes, pass: LogicalPass) -> Result<(), String> {
    let states = planned(graph)?;
    for ((_, node), states) in graph.nodes.iter_mut().zip(&states) {
        let view = crate::passes::Node {
            ops: &node.ops,
            states,
        };
        if let Some(order) = crate::passes::run(pass, &view)? {
            node.ops = order.iter().map(|&i| node.ops[i].clone()).collect();
        }
    }
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::share::Written;

    const DECODE: &str = r#"{"decode": {"column": 0, "source": {"format": "image_bytes"}}}"#;

    fn optimized(nodes: &str, outputs: &str, passes: &Passes) -> Result<Nodes, String> {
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

    fn all() -> Passes {
        Passes {
            share: true,
            node: LogicalPass::NAMED.iter().map(|(_, pass)| *pass).collect(),
        }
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
            &Passes::default(),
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
