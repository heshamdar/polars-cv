//! A graph node's value for one row, in whichever domain it produced.

use std::sync::Arc;

use view_buffer::geometry::contour::Outline;
use view_buffer::ops::Domain;
use view_buffer::ViewBuffer;

use crate::execute::{Decoded, Place};

/// A graph node's output for one row, in any of the four domains.
///
/// Uses `Arc` for cheap cloning and efficient graph caching
/// without copying data.
#[derive(Debug, Clone)]
pub(crate) enum NodeOutput {
    /// Array/image data (reference-counted for cheap cloning).
    Buffer(Arc<ViewBuffer>),
    /// The part of a decoded image that the row reads. Only a node that starts
    /// with a crop reads it (`CompiledGraph::reads`), and places that crop
    /// where the part lies; to anything else it is no buffer.
    Part(Arc<ViewBuffer>, Arc<Place>),
    /// Extracted contours (geometry domain).
    /// `dropped_nulls` counts the null members a contour source left out
    /// ([`Self::from_contour_source`]): a set-wise step (a union, a
    /// rasterize) ignores them, as an aggregate ignores nulls; a member-wise
    /// one (an area per member) has no null to put in their place and
    /// refuses (`namespaces::exec`).
    Contours {
        members: Arc<Vec<Outline>>,
        dropped_nulls: usize,
    },
    /// A single value: a buffer of one element, in its own dtype, so that an
    /// op in the next node reads what it would have read in this one.
    Scalar(Arc<ViewBuffer>),
    /// Multiple scalar values (bbox, centroid, etc.).
    Vector(Arc<Vec<f64>>),
}

impl NodeOutput {
    /// Get the domain of this output.
    pub(crate) fn domain(&self) -> Domain {
        match self {
            NodeOutput::Buffer(_) | NodeOutput::Part(..) => Domain::Buffer,
            NodeOutput::Contours { .. } => Domain::Contour,
            NodeOutput::Scalar(_) => Domain::Scalar,
            NodeOutput::Vector(_) => Domain::Vector,
        }
    }

    /// Try to extract a buffer from this output.
    pub(crate) fn as_buffer(&self) -> Option<&Arc<ViewBuffer>> {
        match self {
            NodeOutput::Buffer(buf) => Some(buf),
            _ => None,
        }
    }

    /// Try to extract contours from this output.
    pub(crate) fn as_contours(&self) -> Option<&Arc<Vec<Outline>>> {
        match self {
            NodeOutput::Contours { members, .. } => Some(members),
            _ => None,
        }
    }

    /// Create a Buffer output from a ViewBuffer (takes ownership).
    pub(crate) fn from_buffer(buf: ViewBuffer) -> Self {
        NodeOutput::Buffer(Arc::new(buf))
    }

    /// A decoded image, or the part of it that was decoded.
    pub(crate) fn from_decoded(decoded: Decoded) -> Self {
        let pixels = Arc::new(decoded.pixels);
        match decoded.place {
            Some(place) => NodeOutput::Part(pixels, Arc::new(place)),
            None => NodeOutput::Buffer(pixels),
        }
    }

    /// Create a Contours output from a Vec of contours.
    pub(crate) fn from_contours(contours: Vec<Outline>) -> Self {
        NodeOutput::Contours {
            members: Arc::new(contours),
            dropped_nulls: 0,
        }
    }

    /// A contour column's set as a pipeline value: its present members, and
    /// how many null ones it held.
    pub(crate) fn from_contour_source(members: Vec<Option<Outline>>) -> Self {
        let total = members.len();
        let present = crate::namespaces::columns::present(members);
        NodeOutput::Contours {
            dropped_nulls: total - present.len(),
            members: Arc::new(present),
        }
    }

    /// How many null members the set's source left out (0 for anything
    /// that is not a contour set).
    pub(crate) fn dropped_nulls(&self) -> usize {
        match self {
            NodeOutput::Contours { dropped_nulls, .. } => *dropped_nulls,
            _ => 0,
        }
    }

    /// Create a Scalar output from the one-value buffer an op gave; any other
    /// buffer is an internal error, reported by its shape.
    pub(crate) fn from_one_value(one: ViewBuffer) -> Result<Self, String> {
        match one.shape().iter().product() {
            1usize => Ok(NodeOutput::Scalar(Arc::new(one))),
            _ => Err(format!(
                "internal: an op over scalars gave shape {:?}",
                one.shape()
            )),
        }
    }

    /// Create a Scalar output of a measure, in f64.
    pub(crate) fn from_scalar(val: f64) -> Self {
        NodeOutput::Scalar(Arc::new(ViewBuffer::from_scalar(val)))
    }

    /// Create a Vector output.
    pub(crate) fn from_vector(vals: Vec<f64>) -> Self {
        NodeOutput::Vector(Arc::new(vals))
    }
}
