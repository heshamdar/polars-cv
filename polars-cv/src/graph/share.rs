//! Common-subexpression elimination over a graph's nodes: which ops compute
//! one value, and which runs of ops become one node.
//!
//! **Value numbering.** Every op of every node is an *atom*, named by what it
//! computes: the atom before it (the node's decode, or the atom its input
//! node ends on) and the typed op, with the nodes it reads as their atoms. A
//! decode atom is its column and source. Two atoms with one name are one atom
//! (the ops' own `PartialEq`, not their spelling), so equal work is shared
//! wherever it was written.
//!
//! **Chain fusion.** The atoms the outputs need form a DAG. An atom ends a
//! node where it must be addressable (an output, an operand some op reads by
//! id) or where it is not read by exactly one atom; each run between such
//! ends becomes one node.
//!
//! This decides and does not rebuild: [`share`] answers with each run as the
//! written ops it is made of, and the caller plans them.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use super::types::{GraphNode, NodeInput};
use crate::catalog::TypedOp;
use crate::formats::source::Source;

/// The graph as written: its nodes in their written order, and the nodes the
/// outputs read.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Written {
    pub(crate) nodes: Vec<(String, GraphNode)>,
    pub(crate) outputs: Vec<String>,
}

/// One node of the shared graph.
#[derive(Debug, Serialize, PartialEq)]
pub(crate) struct Run {
    /// The written node its first atom came from.
    pub(crate) first: String,
    /// The run it reads (an index into the answer); `None` for a root, which
    /// decodes `first`'s column through `first`'s source.
    pub(crate) input: Option<usize>,
    /// Where the state it enters is planned: `(node, op boundary)`. `None`
    /// for a root.
    pub(crate) entering: Option<(String, usize)>,
    /// Its ops, each as `(written node, op position)`.
    pub(crate) ops: Vec<(String, usize)>,
    /// The written nodes it computes, in written order.
    pub(crate) computes: Vec<String>,
    /// Its place among the nodes: a root's is its decode's first appearance
    /// in written order, and every other run follows the roots.
    pub(crate) rank: usize,
}

/// What an atom computes, as compared.
#[derive(Debug, PartialEq)]
enum Value {
    Decode {
        column: usize,
        source: Source,
    },
    /// The op, with each node it reads named by its atom.
    Op(TypedOp),
}

struct Atom {
    /// The atom it follows; `None` for a decode.
    prev: Option<usize>,
    value: Value,
    /// Where it was first written: `(node, op position)`, `None` for a decode.
    origin: (usize, Option<usize>),
    /// The atoms its op reads by id.
    reads: Vec<usize>,
}

/// Whether two values are one: equal, and printed alike. `==` alone is
/// wrong both ways for a float parameter. A NaN is unequal to itself, which
/// would leave an op holding one unshared, so a value unequal to itself
/// compares by how it prints, where NaN is NaN. And `-0.0 == 0.0`, though an
/// op given one writes a different sign bit than given the other; they
/// print differently. A decode has no float parameter and holds a map
/// (`cloud_options`), which prints in an order of its own, so decodes
/// compare by `==` alone.
fn same(a: &Value, b: &Value) -> bool {
    if let (Value::Decode { .. }, Value::Decode { .. }) = (a, b) {
        return a == b;
    }
    #[allow(clippy::eq_op)]
    let reflexive = a == a;
    (a == b || !reflexive) && format!("{a:?}") == format!("{b:?}")
}

/// The runs of `nodes` (in their written order) that `outputs` need, each
/// after the runs it reads. `commutes(node, position)` says whether that op
/// and the one with its input and its operand exchanged are one value
/// (`BinaryOp::commutative`).
pub(crate) fn share(
    nodes: &[(String, GraphNode)],
    outputs: &[String],
    commutes: &dyn Fn(usize, usize) -> bool,
) -> Result<Vec<Run>, String> {
    let index: HashMap<&str, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, (id, _))| (id.as_str(), i))
        .collect();
    let at = |id: &str| {
        index
            .get(id)
            .copied()
            .ok_or_else(|| format!("node '{id}' is not in the graph"))
    };

    let mut atoms: Vec<Atom> = Vec::new();
    // The atoms following each atom (decodes follow `None`): where an equal
    // one is looked for.
    let mut following: HashMap<Option<usize>, Vec<usize>> = HashMap::new();
    fn find(
        atoms: &[Atom],
        following: &HashMap<Option<usize>, Vec<usize>>,
        prev: Option<usize>,
        value: &Value,
    ) -> Option<usize> {
        let after = following.get(&prev)?;
        after
            .iter()
            .copied()
            .find(|&a| same(&atoms[a].value, value))
    }
    let mut intern = |atom: Atom, exchanged: Option<(usize, Value)>| -> usize {
        let found = find(&atoms, &following, atom.prev, &atom.value).or_else(|| {
            let (prev, value) = exchanged.as_ref()?;
            find(&atoms, &following, Some(*prev), value)
        });
        if let Some(same) = found {
            return same;
        }
        following.entry(atom.prev).or_default().push(atoms.len());
        atoms.push(atom);
        atoms.len() - 1
    };

    let mut last: Vec<Option<usize>> = vec![None; nodes.len()]; // each node's last atom
    let mut decode: Vec<Option<usize>> = vec![None; nodes.len()];
    for n in topological(nodes, &index)? {
        let node = &nodes[n].1;
        let done = |id: &str| -> Result<usize, String> {
            last[at(id)?].ok_or_else(|| format!("node '{id}' is read before it is computed"))
        };
        let mut atom = match &node.input {
            NodeInput::Decode { column, source } => {
                let value = Value::Decode {
                    column: *column,
                    source: source.clone(),
                };
                let atom = intern(
                    Atom {
                        prev: None,
                        value,
                        origin: (n, None),
                        reads: Vec::new(),
                    },
                    None,
                );
                decode[n] = Some(atom);
                atom
            }
            NodeInput::Node(id) => done(id)?,
        };
        for (position, op) in node.ops.iter().enumerate() {
            let mut op = op.clone();
            let mut reads = Vec::new();
            for operand in op.operands_mut() {
                let read = done(&operand.0)?;
                operand.0 = format!("@{read}");
                reads.push(read);
            }
            // The same op read the other way round: its operand as its
            // input, its input as its operand.
            let exchanged = match reads[..] {
                [operand] if commutes(n, position) => {
                    let mut other = op.clone();
                    for read in other.operands_mut() {
                        read.0 = format!("@{atom}");
                    }
                    Some((operand, Value::Op(other)))
                }
                _ => None,
            };
            atom = intern(
                Atom {
                    prev: Some(atom),
                    value: Value::Op(op),
                    origin: (n, Some(position)),
                    reads,
                },
                exchanged,
            );
        }
        last[n] = Some(atom);
    }
    let last: Vec<usize> = last.into_iter().flatten().collect();

    // The atoms the outputs need, and which of them must end a node.
    let outputs = outputs
        .iter()
        .map(|id| Ok(last[at(id)?]))
        .collect::<Result<HashSet<usize>, String>>()?;
    let mut needed = vec![false; atoms.len()];
    let mut stack: Vec<usize> = outputs.iter().copied().collect();
    while let Some(atom) = stack.pop() {
        if !std::mem::replace(&mut needed[atom], true) {
            stack.extend(&atoms[atom].reads);
            stack.extend(atoms[atom].prev);
        }
    }
    let needed: Vec<usize> = (0..atoms.len()).filter(|&a| needed[a]).collect();
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); atoms.len()];
    let mut operand: HashSet<usize> = HashSet::new();
    for &atom in &needed {
        if let Some(before) = atoms[atom].prev {
            readers[before].push(atom);
        }
        operand.extend(&atoms[atom].reads);
    }
    let ends_a_node = |atom: usize| {
        outputs.contains(&atom) || operand.contains(&atom) || readers[atom].len() != 1
    };

    // Each run, by its first atom's number; then each after the runs it reads.
    let mut runs: Vec<Vec<usize>> = Vec::new();
    let mut ending: HashMap<usize, usize> = HashMap::new(); // last atom -> run
    for &atom in &needed {
        if atoms[atom].prev.is_none_or(ends_a_node) {
            let mut run = vec![atom];
            while !ends_a_node(run[run.len() - 1]) {
                run.push(readers[run[run.len() - 1]][0]);
            }
            ending.insert(run[run.len() - 1], runs.len());
            runs.push(run);
        }
    }
    let mut order: Vec<usize> = Vec::new();
    let mut placed = vec![false; runs.len()];
    fn place(
        r: usize,
        runs: &[Vec<usize>],
        atoms: &[Atom],
        ending: &HashMap<usize, usize>,
        placed: &mut [bool],
        order: &mut Vec<usize>,
    ) {
        if std::mem::replace(&mut placed[r], true) {
            return;
        }
        let before = atoms[runs[r][0]].prev;
        let reads = runs[r].iter().flat_map(|&a| atoms[a].reads.iter().copied());
        for dep in before.into_iter().chain(reads) {
            if let Some(&dep) = ending.get(&dep) {
                place(dep, runs, atoms, ending, placed, order);
            }
        }
        order.push(r);
    }
    for r in 0..runs.len() {
        place(r, &runs, &atoms, &ending, &mut placed, &mut order);
    }
    let slot: HashMap<usize, usize> = order.iter().enumerate().map(|(i, &r)| (r, i)).collect();

    let mut roots: Vec<usize> = Vec::new(); // distinct decodes, in written order
    for atom in decode.iter().flatten() {
        if !roots.contains(atom) {
            roots.push(*atom);
        }
    }
    let id = |n: usize| nodes[n].0.clone();
    Ok(order
        .iter()
        .map(|&r| {
            let run = &runs[r];
            let before = atoms[run[0]].prev;
            let end = run[run.len() - 1];
            Run {
                first: id(atoms[run[0]].origin.0),
                input: before.map(|b| slot[&ending[&b]]),
                entering: before.map(|b| {
                    let (node, position) = atoms[b].origin;
                    (id(node), position.map_or(0, |p| p + 1))
                }),
                ops: run
                    .iter()
                    .filter_map(|&a| {
                        let (node, position) = atoms[a].origin;
                        Some((id(node), position?))
                    })
                    .collect(),
                computes: (0..nodes.len())
                    .filter(|&n| last[n] == end)
                    .map(id)
                    .collect(),
                rank: roots
                    .iter()
                    .position(|&a| a == run[0])
                    .unwrap_or(roots.len()),
            }
        })
        .collect())
}

/// Every node, each after the nodes it reads; a cycle is refused.
fn topological(
    nodes: &[(String, GraphNode)],
    index: &HashMap<&str, usize>,
) -> Result<Vec<usize>, String> {
    #[derive(Clone, Copy, PartialEq)]
    enum Mark {
        Unseen,
        Open,
        Done,
    }
    fn visit(
        n: usize,
        nodes: &[(String, GraphNode)],
        index: &HashMap<&str, usize>,
        marks: &mut [Mark],
        order: &mut Vec<usize>,
    ) -> Result<(), String> {
        match marks[n] {
            Mark::Done => return Ok(()),
            Mark::Open => return Err(format!("Cycle detected in graph at node '{}'", nodes[n].0)),
            Mark::Unseen => marks[n] = Mark::Open,
        }
        for dependency in nodes[n].1.dependencies() {
            let d = *index
                .get(dependency)
                .ok_or_else(|| format!("node '{dependency}' is not in the graph"))?;
            visit(d, nodes, index, marks, order)?;
        }
        marks[n] = Mark::Done;
        order.push(n);
        Ok(())
    }
    let mut marks = vec![Mark::Unseen; nodes.len()];
    let mut order = Vec::with_capacity(nodes.len());
    for n in 0..nodes.len() {
        visit(n, nodes, index, &mut marks, &mut order)?;
    }
    Ok(order)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runs(nodes: &str, outputs: &str) -> Vec<Run> {
        let written: Written =
            crate::wire::from_str(&format!(r#"{{"nodes": {nodes}, "outputs": {outputs}}}"#))
                .unwrap();
        share(&written.nodes, &written.outputs, &|_, _| false).unwrap()
    }

    const DECODE: &str = r#"{"decode": {"column": 0, "source": {"format": "image_bytes"}}}"#;
    const GRAY: &str = r#"{"op": "grayscale"}"#;
    const FLIP: &str = r#"{"op": "flip", "axes": [1]}"#;

    /// Two nodes written alike are one run, which computes both.
    #[test]
    fn equal_nodes_are_one_run() {
        let node = format!(r#"{{"input": {DECODE}, "ops": [{GRAY}]}}"#);
        let got = runs(
            &format!(r#"[["a", {node}], ["b", {node}]]"#),
            r#"["a", "b"]"#,
        );
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].computes, ["a", "b"]);
        assert_eq!(got[0].ops, [("a".to_string(), 0)]);
        assert_eq!((got[0].input, got[0].rank), (None, 0));
    }

    /// A shared prefix is its own run; each branch reads it.
    #[test]
    fn a_fork_ends_a_run() {
        let got = runs(
            &format!(
                r#"[["a", {{"input": {DECODE}, "ops": [{GRAY}, {FLIP}]}}],
                    ["b", {{"input": {DECODE}, "ops": [{GRAY}]}}]]"#
            ),
            r#"["a", "b"]"#,
        );
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].computes, ["b"]);
        assert_eq!(got[1].input, Some(0));
        assert_eq!(got[1].entering, Some(("a".to_string(), 1)));
        assert_eq!(got[1].ops, [("a".to_string(), 1)]);
    }

    /// A chain written as several nodes, read by nothing else, is one run.
    #[test]
    fn a_linear_chain_fuses() {
        let got = runs(
            &format!(
                r#"[["a", {{"input": {DECODE}, "ops": [{GRAY}]}}],
                    ["b", {{"input": {{"node": "a"}}, "ops": [{FLIP}]}}]]"#
            ),
            r#"["b"]"#,
        );
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].ops, [("a".to_string(), 0), ("b".to_string(), 0)]);
        assert_eq!(got[0].computes, ["b"]);
    }

    /// Ops reading different nodes differ; ops reading equal nodes do not.
    #[test]
    fn operands_compare_by_what_they_compute() {
        let root = format!(r#"{{"input": {DECODE}, "ops": [{GRAY}]}}"#);
        let add = |other: &str| {
            format!(r#"{{"input": {{"node": "a"}}, "ops": [{{"op": "add", "other": "{other}"}}]}}"#)
        };
        let got = runs(
            &format!(
                r#"[["a", {root}], ["b", {root}], ["x", {}], ["y", {}]]"#,
                add("a"),
                add("b")
            ),
            r#"["x", "y"]"#,
        );
        assert_eq!(got.len(), 2);
        assert_eq!(got[1].computes, ["x", "y"]);
    }

    /// `a op b` and `b op a` are one value where the op commutes, and two
    /// where it does not; the one written first is the one kept.
    #[test]
    fn exchanged_operands_are_one_value_where_the_op_commutes() {
        let root = |column: usize| {
            format!(
                r#"{{"input": {{"decode": {{"column": {column}, "source": {{"format": "image_bytes"}}}}}}, "ops": []}}"#
            )
        };
        let and = |input: &str, other: &str| {
            format!(
                r#"{{"input": {{"node": "{input}"}}, "ops": [{{"op": "bitwise_and", "other": "{other}"}}]}}"#
            )
        };
        let written: Written = crate::wire::from_str(&format!(
            r#"{{"nodes": [["a", {}], ["b", {}], ["x", {}], ["y", {}]], "outputs": ["x", "y"]}}"#,
            root(0),
            root(1),
            and("a", "b"),
            and("b", "a")
        ))
        .unwrap();
        let shared =
            |commutes: bool| share(&written.nodes, &written.outputs, &|_, _| commutes).unwrap();
        let one = shared(true);
        // `a`'s decode has one reader now, so it runs with the op.
        assert_eq!(one.len(), 2);
        assert_eq!(one[1].computes, ["x", "y"]);
        assert_eq!(one[1].ops, [("x".to_string(), 0)]);
        assert_eq!(shared(false).len(), 4);
    }

    #[test]
    fn a_node_the_graph_does_not_have_is_refused() {
        let written: Written = crate::wire::from_str(
            r#"{"nodes": [["a", {"input": {"node": "zz"}, "ops": []}]], "outputs": ["a"]}"#,
        )
        .unwrap();
        assert_eq!(
            share(&written.nodes, &written.outputs, &|_, _| false).unwrap_err(),
            "node 'zz' is not in the graph"
        );
    }
}
