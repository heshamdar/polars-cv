//! Compiled, cacheable form of a pipeline graph.
//!
//! [`CompiledGraph`] is a pure function of the plugin kwargs (`graph_json`):
//! JSON parsing, topological ordering, nested-parameter hoisting, and static
//! (all-literal) op resolution
//! all happen once at compile time. Because the plugin is registered as
//! elementwise, the streaming engine invokes it once **per morsel** — the
//! process-wide cache ([`get_or_compile`]) makes repeat invocations pay only
//! a hash lookup instead of re-parsing and re-compiling the graph.
//!
//! # Cache-safety invariants
//!
//! A `CompiledGraph` must contain **nothing derived from the data**:
//!
//! - no input dtypes (the `"auto"` dtype/ndim resolution from the input
//!   column type happens per call in [`resolved_output_specs`]),
//! - no shapes, row counts, null masks, or any first-row-derived facts.
//!
//! Per-row decode, per-row shapes, and per-row nulls remain exactly per-row,
//! so one cached graph is valid for inputs of any size, dtype mix, or null
//! pattern. A cache hit additionally requires **full string equality** of the
//! key — the hash alone is never trusted.
//!
//! A `CompiledGraph` must also contain **no credential**. The key and the
//! compiled form are the graph with every `cloud_options` value replaced by a
//! placeholder ([`credentials::split`]); `compile` accepts only that redacted
//! form, and a call's parsed options travel beside the cached graph into
//! `execute` and on to its fetchers, so each call reads with its own.

mod cache;
mod compile;
mod credentials;
mod run;
#[cfg(test)]
mod tests;

pub(crate) use cache::get_or_compile;
#[cfg(test)]
pub(crate) use compile::CompiledGraph;
pub(crate) use compile::{
    column_facts_pending, peel_nesting, planned_node_states, resolved_output_specs,
};
