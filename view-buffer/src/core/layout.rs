//! Memory layout: `Layout` (shape, byte strides, offset, dtype) and
//! `LayoutFacts`, the one place its predicates (contiguous, packed rows, what
//! an external library accepts) are answered.

use crate::core::dtype::DType;
use smallvec::SmallVec;

/// A layout's sizes, one per axis. Inline up to rank 4 (an image, or a batch
/// of them), so copying a layout or asking it a question allocates nothing:
/// the executor does both several times per row.
pub type Dims = SmallVec<[usize; 4]>;

/// A layout's strides in bytes, one per axis; inline like [`Dims`].
pub type Strides = SmallVec<[isize; 4]>;

/// External layout requirements for different libraries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExternalLayout {
    NdArray,
    ImageCrate,
    FastImageResize,
}

/// Canonical layout facts used for validation.
/// This acts as the "Single Source of Truth" for all layout predicate logic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayoutFacts {
    pub rank: usize,
    pub shape: Dims,
    pub strides: Strides, // Strides in BYTES
    pub dtype: DType,
    pub offset: usize, // Offset in BYTES
}

impl LayoutFacts {
    /// Creates a new LayoutFacts from the given parameters.
    pub fn new(shape: &[usize], strides: &[isize], dtype: DType, offset: usize) -> Self {
        Self {
            rank: shape.len(),
            shape: Dims::from_slice(shape),
            strides: Strides::from_slice(strides),
            dtype,
            offset,
        }
    }

    /// Returns true if the layout is contiguous (C-order/row-major).
    pub fn is_contiguous(&self) -> bool {
        is_c_contiguous(&self.shape, &self.strides, self.dtype)
    }

    /// Returns true if the layout is channels-last (HWC format).
    pub fn is_channels_last(&self) -> bool {
        // Rank 3 and stride of last dim (C) is exactly the element size (1 element)
        self.rank == 3 && self.strides[2] == self.dtype.size_of() as isize
    }

    /// Returns true if rows are densely packed (may have padding between rows).
    pub fn is_dense_rows(&self) -> bool {
        // "rows contiguous but may have padding"
        // This checks if pixels are packed tightly within a row.
        let elem_size = self.dtype.size_of() as isize;

        if self.rank == 2 {
            // [H, W]: Stride between pixels (W) must be element size
            self.strides[1] == elem_size
        } else if self.rank == 3 {
            // [H, W, C]: Stride between channels (C) must be element size
            //            Stride between pixels (W) must be C * element size
            let c = self.shape[2] as isize;
            self.strides[2] == elem_size && self.strides[1] == c * elem_size
        } else {
            false
        }
    }

    /// Returns true if all strides are positive.
    ///
    /// Negative strides occur in flipped buffers and cannot be represented
    /// by external libraries that expect forward iteration (e.g., image crate).
    pub fn has_positive_strides(&self) -> bool {
        self.strides.iter().all(|&s| s >= 0)
    }

    /// Primary Predicate: Checks if this layout meets the requirements of a target crate.
    pub fn compatible_with(&self, target: ExternalLayout) -> bool {
        match target {
            ExternalLayout::NdArray => {
                // ndarray supports arbitrary strides (assuming element alignment)
                true
            }
            ExternalLayout::ImageCrate => {
                // image crate requires:
                // 1. Rank 2 (Grey) or 3 (RGB/A)
                // 2. Channels last (for Rank 3)
                // 3. Dense rows (no gaps between pixels)
                // 4. Positive strides (no flipped buffers - can't iterate backwards)
                (self.rank == 2 || self.rank == 3)
                    && (self.rank != 3 || self.is_channels_last())
                    && self.is_dense_rows()
                    && self.has_positive_strides()
            }
            ExternalLayout::FastImageResize => {
                // fast_image_resize reads one row at a time, so only the
                // pixels within a row must be packed: the row stride may be
                // anything (a crop's gap, a vertical flip's negative stride).
                self.is_dense_rows()
            }
        }
    }
}

/// Whether `strides` are the C-order (row-major) strides of `shape` for
/// `dtype`: the one contiguity rule, read by [`LayoutFacts`] and [`Layout`]
/// alike, compared innermost first and without allocating.
fn is_c_contiguous(shape: &[usize], strides: &[isize], dtype: DType) -> bool {
    let mut expected = dtype.size_of() as isize;
    for (&size, &stride) in shape.iter().zip(strides).rev() {
        if stride != expected {
            return false;
        }
        expected *= size as isize;
    }
    true
}

/// Persistent storage for layout information.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    pub shape: Dims,
    pub strides: Strides,
    pub offset: usize,
    pub dtype: DType,
}

/// How far a strided view reaches from its first logical element, in bytes:
/// `(lowest, highest)` element offset over every index, `lowest <= 0 <=
/// highest`. **The one reach computation**: a blob header and a tensor row
/// are both untrusted `(shape, strides)` pairs checked against the bytes
/// they claim. In `i128`, so no pair of `usize`/`isize` values overflows.
/// Meaningful for a view with at least one element.
pub fn strided_reach(shape: &[usize], strides: &[isize]) -> (i128, i128) {
    let (mut lowest, mut highest) = (0i128, 0i128);
    for (&dim, &stride) in shape.iter().zip(strides) {
        let reach = (dim as i128 - 1) * stride as i128;
        if reach >= 0 {
            highest += reach;
        } else {
            lowest += reach;
        }
    }
    (lowest, highest)
}

impl Layout {
    /// Creates a new contiguous layout with the given shape and dtype.
    pub fn new_contiguous(shape: impl Into<Dims>, dtype: DType) -> Self {
        let shape = shape.into();
        let mut strides = Strides::from_elem(0, shape.len());
        let mut current_stride = dtype.size_of() as isize;

        // The one place a shape becomes a byte count. Checked in every
        // profile: a count past `isize` would wrap in release into strides
        // that address the wrong bytes. (A buffer of no elements has no byte
        // to address, whatever its other axes say.)
        let empty = shape.contains(&0);
        for i in (0..shape.len()).rev() {
            strides[i] = current_stride;
            current_stride = match isize::try_from(shape[i])
                .ok()
                .and_then(|n| current_stride.checked_mul(n))
            {
                Some(bytes) => bytes,
                None if empty => 0,
                None => panic!(
                    "a buffer of shape {:?} and dtype {} is more bytes than can be addressed",
                    shape.as_slice(),
                    dtype.numpy_name()
                ),
            };
        }

        Self {
            shape,
            strides,
            offset: 0,
            dtype,
        }
    }

    /// Returns the total number of elements in the layout.
    pub fn num_elements(&self) -> usize {
        self.shape.iter().product()
    }

    /// Returns true if the layout is contiguous.
    pub fn is_contiguous(&self) -> bool {
        is_c_contiguous(&self.shape, &self.strides, self.dtype)
    }

    /// Returns true if the layout is compatible with the target external layout.
    pub fn is_compatible_with(&self, target: ExternalLayout) -> bool {
        LayoutFacts::from(self).compatible_with(target)
    }
}

// Convert Layout storage to LayoutFacts view
impl From<&Layout> for LayoutFacts {
    fn from(l: &Layout) -> Self {
        Self::new(&l.shape, &l.strides, l.dtype, l.offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `[8, 6, 3]` f32 facts with the given byte strides and offset.
    fn f32_hwc(shape: &[usize], strides: &[isize], offset: usize) -> LayoutFacts {
        LayoutFacts::new(shape, strides, DType::F32, offset)
    }

    /// fast_image_resize reads a view row by row, so any layout whose pixels
    /// are packed within each row is resized where it lies: a crop (padded
    /// rows) and a vertical flip (negative row stride) included. Anything
    /// that is not packed within a row — a horizontal flip, a transpose, a
    /// channel subset — has to be packed first.
    #[test]
    fn fast_image_resize_takes_any_view_with_packed_rows() {
        let accepted = [
            ("contiguous", f32_hwc(&[8, 6, 3], &[72, 12, 4], 0)),
            ("crop", f32_hwc(&[4, 3, 3], &[72, 12, 4], 84)),
            ("flip_v", f32_hwc(&[8, 6, 3], &[-72, 12, 4], 504)),
            (
                "rank 2 crop",
                LayoutFacts::new(&[4, 3], &[24, 4], DType::F32, 28),
            ),
        ];
        for (label, facts) in accepted {
            assert!(
                facts.compatible_with(ExternalLayout::FastImageResize),
                "{label} was refused"
            );
        }
        let refused = [
            ("flip_h", f32_hwc(&[8, 6, 3], &[72, -12, 4], 60)),
            ("transpose", f32_hwc(&[6, 8, 3], &[12, 72, 4], 0)),
            ("channel subset", f32_hwc(&[8, 6, 2], &[72, 12, 4], 0)),
            ("reversed channels", f32_hwc(&[8, 6, 3], &[72, 12, -4], 8)),
            ("rank 1", LayoutFacts::new(&[8], &[4], DType::F32, 0)),
            (
                "rank 4",
                LayoutFacts::new(&[1, 8, 6, 3], &[576, 72, 12, 4], DType::F32, 0),
            ),
        ];
        for (label, facts) in refused {
            assert!(
                !facts.compatible_with(ExternalLayout::FastImageResize),
                "{label} was accepted"
            );
        }
    }
}
