//! Core types for the view-buffer framework.
//!
//! This module contains the fundamental types used throughout the crate:
//! - [`DType`] - Data type enumeration
//! - [`ViewType`] - Trait for mapping Rust types to DType
//! - [`Layout`], [`LayoutFacts`] - Memory layout tracking
//! - [`ViewBuffer`], [`BufferStorage`], [`BufferError`] - Buffer storage and views

pub mod buffer;
pub mod bytes;
pub mod convert;
pub(crate) mod cut;
pub(crate) mod dispatch;
pub mod dtype;
pub mod layout;
// The traversal (`strided`: the walk over a view's memory; `units`: the unit
// copies it is made of; `map`: the element and pixel maps built on it) is
// visible inside `core` only, and `kernels` is declared here, inside that
// boundary, so the kernel bodies are its one user outside this directory: a
// loop over a view's memory written in `ops/`, `geometry/` or `execution/`
// cannot name it and does not compile.
// The files stay in `src/kernels/`, and the crate root re-exports the module,
// so every path still reads `crate::kernels::…`.
#[path = "../kernels/mod.rs"]
pub(crate) mod kernels;
pub(in crate::core) mod map;
pub(crate) mod order;
pub(in crate::core) mod strided;
pub(in crate::core) mod units;

pub use buffer::{BufferError, BufferStorage, ViewBuffer};
pub use bytes::AlignedBytes;
pub use dtype::{DType, ViewType};
pub use layout::{ExternalLayout, Layout, LayoutFacts};
