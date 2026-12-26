//! The pipeline graph: its wire types, its compiled and cached form, the
//! per-row executor, and source decoding and sink encoding.
//!
//! This module provides the graph-based pipeline execution system, including:
//! - `UnifiedGraph`: The main graph structure for multi-output pipelines
//! - `GraphNode`: Individual nodes in the pipeline graph
//! - Source decoding and output encoding utilities

// Internal modules with descriptive names
pub(crate) mod node_output;
pub(crate) mod optimize;
#[path = "types.rs"]
pub(crate) mod types;

pub(crate) mod compiled;
pub(crate) mod row;
pub(crate) mod share;
pub(crate) mod step;

pub(crate) mod sink_kind;

#[cfg(test)]
mod copy_census;
#[cfg(test)]
mod copy_trail;
#[cfg(test)]
mod window_parity;

pub(crate) mod decode;
pub(crate) mod encode;
pub(crate) mod explain;

// Re-exports for crate-level access
pub(crate) use compiled::{get_or_compile, resolved_output_specs};
pub(crate) use encode::dtype_for_output;
pub(crate) use types::RowErrorPolicy;
