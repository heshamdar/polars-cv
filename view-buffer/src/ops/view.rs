//! View operations that perform zero-copy transformations.

use std::ops::Range;

use smallvec::SmallVec;

use crate::core::buffer::ViewBuffer;
use crate::core::dtype::{DType, DTypeCategory, OutputDTypeRule, PlannedDType};
use crate::mode::{known, size, Exec, Literal, Literals, Mode, Param, Resolve as _, Wire};
use crate::ops::shape_rule::{place_axis, resolve_axis, Dim, OpShape, Sym};
use crate::ops::spatial_rule::{Refusal, SpatialDependency};
use crate::ops::traits::{IdentityRule, MemoryEffect, Op};
use polars_cv_macros::{Ops, Resolve};

/// The view ops: zero-copy layout changes. One variant per wire op (see
/// `crate::mode`), plus the engine-internal N-D `Slice` and lattice rotations.
#[derive(Debug, Clone, PartialEq, Ops, Resolve)]
pub enum ViewOp<M: Mode = Exec> {
    /// Extract a rectangular region inside the input.
    ///
    /// A window reaching past the input's edge is refused. ``crop_clip``
    /// keeps the part of such a window inside the input, and ``crop_pad``
    /// keeps its requested size, filled outside.
    #[op(name = "crop", sample = {"top": 1, "left": 1, "height": 2, "width": 2})]
    Crop {
        /// Top offset.
        #[param(default = 0)]
        top: M::V<u32>,
        /// Left offset.
        #[param(default = 0)]
        left: M::V<u32>,
        /// Crop height (None = to end).
        height: Option<M::V<u32>>,
        /// Crop width (None = to end).
        width: Option<M::V<u32>>,
    },
    /// Extract the part of a window that lies inside the input: strips, tiles
    /// and sliding windows near a border. Offsets may be negative, and the
    /// output is smaller than asked where the window reaches past the edge; a
    /// window with nothing inside the input is refused.
    ///
    /// Example:
    ///     >>> pipe = Pipeline().source("image_bytes").crop_clip(left=8, width=24)
    #[op(name = "crop_clip", sample = {"top": -1, "left": 1, "height": 4, "width": 2})]
    CropClip {
        /// Top offset; may be negative.
        #[param(default = 0)]
        top: M::V<i64>,
        /// Left offset; may be negative.
        #[param(default = 0)]
        left: M::V<i64>,
        /// Window height (None = to end).
        height: Option<M::V<u32>>,
        /// Window width (None = to end).
        width: Option<M::V<u32>>,
    },
    /// Extract a ``height`` x ``width`` window at its requested size, filling
    /// what lies outside the input with ``value``: the in-bounds crop
    /// followed by a constant ``pad``. Offsets may be negative, and a window
    /// entirely outside the input is all fill.
    ///
    /// Example:
    ///     >>> pipe = Pipeline().source("image_bytes").crop_pad(top=-8, left=-8, height=64, width=64)
    #[op(name = "crop_pad", sample = {"top": -2, "left": -2, "height": 68, "width": 68, "value": 7.0})]
    CropPad {
        /// Top offset; may be negative.
        #[param(default = 0)]
        top: M::V<i64>,
        /// Left offset; may be negative.
        #[param(default = 0)]
        left: M::V<i64>,
        /// Window height: the output's.
        height: M::V<u32>,
        /// Window width: the output's.
        width: M::V<u32>,
        /// The fill outside the input.
        #[param(default = 0.0)]
        value: M::V<f64>,
    },
    /// Transpose dimensions.
    #[op(name = "transpose", sample = {"axes": [1, 0, 2]})]
    Transpose {
        /// New order of axes: a permutation of every input axis.
        axes: Vec<M::L<u32>>,
    },
    /// Reshape array to new dimensions.
    #[op(name = "reshape", sample = {"shape": [2, 2, 1]})]
    Reshape {
        /// New shape. The number of entries fixes the output rank; each entry may
        /// be a Polars expression.
        shape: Vec<M::V<u32>>,
    },
    /// Flip along specified axes, in every row or where ``when`` holds.
    ///
    /// Example:
    ///     >>> # Orient every view with the chest wall on the left
    ///     >>> pipe = Pipeline().source("image_bytes").flip_h(when=pl.col("view").str.starts_with("R"))
    #[op(name = "flip", sample = {"axes": [1], "when": false})]
    Flip {
        /// Axes to flip.
        axes: Vec<M::L<u32>>,
        /// Whether to flip (default True). Accepts a Polars expression for a
        /// per-row choice: the shape is the same either way.
        #[param(default = true)]
        when: M::V<bool>,
    },
    /// Extract one channel of a multi-channel image: ``[H, W, 1]`` from a
    /// ``[H, W, C]`` input (the shape ``grayscale`` and ``rasterize`` give),
    /// or ``[H, W]`` with ``keepdims=False``. A ``[H, W]`` input is returned
    /// as it is.
    ///
    /// Example:
    ///     >>> pipe = Pipeline().source("image_bytes").channel_select(index=0)  # Red channel
    #[op(name = "channel_select", sample = {"index": 0, "keepdims": false})]
    ChannelSelect {
        /// Channel index to extract (0-based). Accepts a Polars expression for
        /// per-row dynamic selection.
        index: M::V<u32>,
        /// Keep the channel axis, as size 1 (default), or drop it.
        #[param(default = true)]
        keepdims: M::L<bool>,
    },
    /// Remove an axis of size 1: `[H, W, 1]` to `[H, W]` with `axis=-1`. The
    /// same elements in the same order, with no copy. An axis of another size
    /// is refused.
    ///
    /// Example:
    ///     >>> pipe = Pipeline().source("array").squeeze(-1)
    #[op(name = "squeeze", sample = {"axis": -1})]
    Squeeze {
        /// The axis to remove, counted from the end when negative.
        axis: M::L<i32>,
    },
    /// Insert an axis of size 1: `[H, W]` to `[H, W, 1]` with `axis=-1`. The
    /// same elements in the same order, with no copy.
    ///
    /// Example:
    ///     >>> pipe = Pipeline().source("array").expand_dims(-1)
    #[op(name = "expand_dims", sample = {"axis": -1})]
    ExpandDims {
        /// Where the new axis goes in the output, counted from the end when
        /// negative.
        axis: M::L<i32>,
    },
    /// A ``crop`` or ``crop_clip`` window widened by ``halo`` pixels on every
    /// side and clipped to the input: what the optimizer takes before a filter
    /// that reads that far, so the filter's result on the window itself is the
    /// one it has in the whole image.
    ///
    /// It refuses the inputs the ``crop`` or ``crop_clip`` would, in the same
    /// words, so moving a window does not change what a bad one says.
    #[op(name = "crop_halo", visibility = PlanOnly,
         sample = {"top": 2, "left": 1, "height": 3, "width": 2, "clip": false, "halo": 1})]
    CropHalo {
        /// The window's top offset.
        top: M::L<i64>,
        /// The window's left offset.
        left: M::L<i64>,
        /// The window's height (None = to end).
        height: Option<M::L<u32>>,
        /// The window's width (None = to end).
        width: Option<M::L<u32>>,
        /// Whether the window may reach past the input, as ``crop_clip``'s
        /// may, rather than being refused there, as ``crop``'s is.
        clip: M::L<bool>,
        /// How far past the window to read, on every side.
        halo: M::L<u32>,
    },
    // --- Engine-internal, never on the wire.
    /// A window on every axis, `start..end` (`usize::MAX`: to the end of
    /// the axis): the engine's N-D slice, which a wire `Crop` executes as.
    Slice { start: Vec<usize>, end: Vec<usize> },
    /// Rotates 90 degrees clockwise (zero-copy via transpose + flip).
    Rotate90,
    /// Rotates 180 degrees (zero-copy via double flip).
    Rotate180,
    /// Rotates 270 degrees clockwise / 90 degrees counter-clockwise (zero-copy via transpose + flip).
    Rotate270,
}

fn axes_of<M: Mode>(axes: &[M::L<u32>]) -> Vec<usize> {
    axes.iter().map(|a| M::lit(a) as usize).collect()
}

/// Where a clipped or padded crop falls in a concrete input: the in-bounds
/// `start..end` per axis (as [`ViewOp::Slice`] takes it), and for
/// [`ViewOp::CropPad`] the padding around it.
#[derive(Debug, Clone, PartialEq)]
pub struct Placement {
    pub start: Vec<usize>,
    pub end: Vec<usize>,
    /// `(top, bottom, left, right, value)`.
    pub pad: Option<(u32, u32, u32, u32, f64)>,
}

/// The two windows of a [`ViewOp::CropHalo`].
struct HaloWindow {
    /// The `crop` or `crop_clip` the halo surrounds, which decides what is
    /// refused and names it.
    asked: ViewOp<Wire>,
    /// What is read: the `(origin, extent)` of each axis with the halo on
    /// (`None`: to the end), before clipping to the input. In `u64`, so a
    /// halo on the longest window does not overflow.
    read: [(i64, Option<u64>); 2],
}

impl<M: Mode> ViewOp<M> {
    /// `None` for any op but [`ViewOp::CropHalo`], and for one [`check`]
    /// refuses.
    ///
    /// [`check`]: Self::check
    fn halo_window(&self) -> Option<HaloWindow> {
        let ViewOp::CropHalo {
            top,
            left,
            height,
            width,
            clip,
            halo,
        } = self
        else {
            return None;
        };
        let (top, left, halo) = (M::lit(top), M::lit(left), M::lit(halo));
        let (height, width) = (height.as_ref().map(M::lit), width.as_ref().map(M::lit));
        let (h, w) = (height.map(Param::Lit), width.map(Param::Lit));
        let asked = if M::lit(clip) {
            ViewOp::CropClip {
                top: Param::Lit(top),
                left: Param::Lit(left),
                height: h,
                width: w,
            }
        } else {
            ViewOp::Crop {
                top: Param::Lit(u32::try_from(top).ok()?),
                left: Param::Lit(u32::try_from(left).ok()?),
                height: h,
                width: w,
            }
        };
        let read = |origin: i64, len: Option<u32>| {
            let origin = origin.saturating_sub(i64::from(halo));
            (origin, len.map(|n| u64::from(n) + 2 * u64::from(halo)))
        };
        Some(HaloWindow {
            asked,
            read: [read(top, height), read(left, width)],
        })
    }
}

impl ViewOp {
    /// The `crop` or `crop_clip` a [`ViewOp::CropHalo`] is the halo of.
    pub fn asked(&self) -> Option<ViewOp> {
        self.halo_window()?.asked.resolve(&Literals).ok()
    }

    /// Where this clipped or padded crop falls in an input of `shape`
    /// (validated to have an image plane), by [`place_axis`]; `None` for any
    /// other op.
    pub fn place(&self, shape: &[usize]) -> Option<Placement> {
        let (top, left, height, width, fill) = match self {
            ViewOp::CropClip {
                top,
                left,
                height,
                width,
            } => (
                *top,
                *left,
                height.map(u64::from),
                width.map(u64::from),
                None,
            ),
            ViewOp::CropPad {
                top,
                left,
                height,
                width,
                value,
            } => (
                *top,
                *left,
                Some(u64::from(*height)),
                Some(u64::from(*width)),
                Some(*value),
            ),
            ViewOp::CropHalo { .. } => {
                let [(top, height), (left, width)] = self.halo_window()?.read;
                (top, left, height, width, None)
            }
            ViewOp::Crop { .. }
            | ViewOp::Transpose { .. }
            | ViewOp::Reshape { .. }
            | ViewOp::Flip { .. }
            | ViewOp::ChannelSelect { .. }
            | ViewOp::Squeeze { .. }
            | ViewOp::ExpandDims { .. }
            | ViewOp::Slice { .. }
            | ViewOp::Rotate90
            | ViewOp::Rotate180
            | ViewOp::Rotate270 => return None,
        };
        let (h, w) = (shape.first().copied()?, shape.get(1).copied()?);
        let (t0, t1, pt, pb) = place_axis(top, height, h);
        let (l0, l1, pl, pr) = place_axis(left, width, w);
        let mut start = vec![0; shape.len()];
        let mut end = vec![usize::MAX; shape.len()];
        (start[0], end[0], start[1], end[1]) = (t0, t1, l0, l1);
        // Within a padded window's own extent, a `u32`.
        let pad = fill
            .map(|value| (pt as u32, pb as u32, pl as u32, pr as u32, value))
            .filter(|&(t, b, l, r, _)| [t, b, l, r] != [0; 4]);
        Some(Placement { start, end, pad })
    }
}

impl<M: Mode> ViewOp<M> {
    /// Whether this is a crop: it reads a window of its input and no other
    /// pixel ([`ViewOp::reads`]).
    pub fn is_crop(&self) -> bool {
        match self {
            ViewOp::Crop { .. }
            | ViewOp::CropClip { .. }
            | ViewOp::CropHalo { .. }
            | ViewOp::CropPad { .. } => true,
            ViewOp::Transpose { .. }
            | ViewOp::Reshape { .. }
            | ViewOp::Flip { .. }
            | ViewOp::ChannelSelect { .. }
            | ViewOp::Squeeze { .. }
            | ViewOp::ExpandDims { .. }
            | ViewOp::Slice { .. }
            | ViewOp::Rotate90
            | ViewOp::Rotate180
            | ViewOp::Rotate270 => false,
        }
    }
}

impl ViewOp {
    /// The rows and columns this crop reads of an input of `shape`: what makes
    /// that input may leave out all others, and give the crop
    /// [`moved_to`](Self::moved_to) the part it did make. `None` for any other
    /// op, for an input the crop refuses, and where it reads no pixel.
    pub fn reads(&self, shape: &[usize]) -> Option<[Range<usize>; 2]> {
        if !self.is_crop() || shape.len() < 2 {
            return None;
        }
        // Asked for every row: no more is allocated than a window takes.
        let dims: SmallVec<[Dim; 4]> = shape.iter().map(|&n| Dim::Known(n)).collect();
        let dtype = PlannedDType::Known(DType::U8);
        self.validate(&[&dims], &[dtype]).ok()?;
        let (start, end) = match self.place(shape) {
            Some(placed) => (placed.start, placed.end),
            None => self.window()?,
        };
        let [rows, columns] = [0, 1].map(|axis| start[axis]..end[axis].min(shape[axis]));
        if rows.is_empty() || columns.is_empty() {
            return None;
        }
        if let ViewOp::CropPad { .. } = self {
            // Refused for its size too, but only where it is larger than its
            // input, which a part is smaller than. Of the widest dtype.
            let mut part = shape.to_vec();
            (part[0], part[1]) = (rows.len(), columns.len());
            let moved = self.moved_to([rows.start, columns.start])?;
            crate::ops::validation::validate_concrete(&moved, &[&part], &[DType::F64]).ok()?;
        }
        Some([rows, columns])
    }

    /// This crop for a part of its input, from a row and a column of it on,
    /// which holds all it [`reads`](Self::reads): it gives the same there.
    /// `None` for any other op.
    pub fn moved_to(&self, [row, column]: [usize; 2]) -> Option<ViewOp> {
        let mut moved = self.clone();
        match &mut moved {
            ViewOp::Crop { top, left, .. } => {
                *top -= row as u32;
                *left -= column as u32;
            }
            ViewOp::CropClip { top, left, .. }
            | ViewOp::CropPad { top, left, .. }
            | ViewOp::CropHalo { top, left, .. } => {
                *top -= row as i64;
                *left -= column as i64;
            }
            ViewOp::Transpose { .. }
            | ViewOp::Reshape { .. }
            | ViewOp::Flip { .. }
            | ViewOp::ChannelSelect { .. }
            | ViewOp::Squeeze { .. }
            | ViewOp::ExpandDims { .. }
            | ViewOp::Slice { .. }
            | ViewOp::Rotate90
            | ViewOp::Rotate180
            | ViewOp::Rotate270 => return None,
        }
        Some(moved)
    }
}

impl ViewOp<Wire> {
    /// The wire name of the op a pipeline names to get this one: its own,
    /// except that a [`ViewOp::CropHalo`] is the `crop` or `crop_clip` it was
    /// made from.
    pub fn written_name(&self) -> Option<&'static str> {
        match self.halo_window() {
            Some(halo) => halo.asked.wire_name(),
            None => self.wire_name(),
        }
    }

    /// This window taken through an op that reads `radius` pixels around
    /// each one ([`SpatialDependency::Neighborhood`](crate::ops::SpatialDependency)):
    /// the window to take *before* that op, this one with a halo of `radius`
    /// ([`ViewOp::CropHalo`]), and the window to take after it, this one in
    /// the first one's coordinates. So
    /// `window(op(x)) == after(op(before(x)))`, and the op reads only what
    /// the window needs.
    ///
    /// The image's own edges stay edges: where the halo is clipped, the op
    /// meets the same border it met in the whole image. A window the input
    /// does not hold is refused as before, by `before`.
    ///
    /// `None` unless this is a window on the H/W plane with every parameter
    /// a literal, holding at least one pixel of some input.
    pub fn dilated(&self, radius: usize) -> Option<(Self, Self)> {
        fn lit<T: Copy>(p: &Param<T>) -> Option<T> {
            match p {
                Param::Lit(v) => Some(*v),
                Param::Slot(_) | Param::This(_) => None,
            }
        }
        // `None` (to the end) stays to the end; `Some` must be a literal.
        fn extent(p: &Option<Param<u32>>) -> Option<Option<u32>> {
            match p {
                None => Some(None),
                Some(p) => lit(p).map(Some),
            }
        }
        // The window asked for, and the halo it already has.
        let (top, left, height, width, clip, halo) = match self {
            ViewOp::Crop {
                top,
                left,
                height,
                width,
            } => (
                i64::from(lit(top)?),
                i64::from(lit(left)?),
                extent(height)?,
                extent(width)?,
                false,
                0,
            ),
            ViewOp::CropClip {
                top,
                left,
                height,
                width,
            } => (
                lit(top)?,
                lit(left)?,
                extent(height)?,
                extent(width)?,
                true,
                0,
            ),
            ViewOp::CropHalo {
                top,
                left,
                height,
                width,
                clip,
                halo,
            } => (
                top.get(),
                left.get(),
                height.as_ref().map(Literal::get),
                width.as_ref().map(Literal::get),
                clip.get(),
                halo.get(),
            ),
            // A padded crop fills outside the input, which the op would then
            // read as data; the rest are not windows.
            ViewOp::CropPad { .. }
            | ViewOp::Transpose { .. }
            | ViewOp::Reshape { .. }
            | ViewOp::Flip { .. }
            | ViewOp::ChannelSelect { .. }
            | ViewOp::Squeeze { .. }
            | ViewOp::ExpandDims { .. }
            | ViewOp::Slice { .. }
            | ViewOp::Rotate90
            | ViewOp::Rotate180
            | ViewOp::Rotate270 => return None,
        };
        let grown = halo.checked_add(u32::try_from(radius).ok()?)?;
        let before = ViewOp::CropHalo {
            top: Literal(top),
            left: Literal(left),
            height: height.map(Literal),
            width: width.map(Literal),
            clip: Literal(clip),
            halo: Literal(grown),
        };
        // One axis of this window in `before`'s coordinates: `(origin,
        // extent)`, both windows starting at the input's first row or column
        // where they reach past it.
        let after = |origin: i64, len: Option<u32>| -> Option<(u32, Option<u32>)> {
            let from = origin.checked_sub(i64::from(halo))?;
            let first = from.max(0);
            let read = origin.checked_sub(i64::from(grown))?.max(0);
            let len = match len {
                None => None,
                Some(len) => {
                    let end = from.checked_add(i64::from(len) + 2 * i64::from(halo))?;
                    // Nothing at or past the first row or column: left to be
                    // refused, or to be empty, where it stands.
                    Some(u32::try_from(end - first).ok().filter(|&n| n > 0)?)
                }
            };
            Some((u32::try_from(first - read).ok()?, len))
        };
        let ((top, height), (left, width)) = (after(top, height)?, after(left, width)?);
        let (height, width) = (height.map(Param::Lit), width.map(Param::Lit));
        // `before` refuses a `crop` the input does not hold, so what is left
        // of it here is all there. A clipped window, or one with a halo of
        // its own, may still end past the input's last row or column.
        let after = if clip || halo > 0 {
            ViewOp::CropClip {
                top: Param::Lit(i64::from(top)),
                left: Param::Lit(i64::from(left)),
                height,
                width,
            }
        } else {
            ViewOp::Crop {
                top: Param::Lit(top),
                left: Param::Lit(left),
                height,
                width,
            }
        };
        Some((before, after))
    }

    /// Whether this window, taken right after `earlier` (another window),
    /// provably keeps everything `earlier` let through: it starts at or
    /// before the first row and column, and reaches at least as far as
    /// `earlier` can be tall and wide. Taking it then changes nothing.
    ///
    /// `false` wherever that is not proven: a per-row parameter, an op that
    /// is not a window, or an `earlier` that runs to the end of its input
    /// while this one stops at a size.
    pub fn keeps_all_of(&self, earlier: &Self) -> bool {
        // (origin, extent) per axis, for a window on the H/W plane.
        type Axes = [(Sym<i64>, Option<Sym<usize>>); 2];
        fn window(op: &ViewOp<Wire>) -> Option<Axes> {
            let len = |p: &Option<Param<u32>>| p.as_ref().map(|p| Wire::sym(p).map(|n| n as usize));
            match op {
                ViewOp::Crop {
                    top,
                    left,
                    height,
                    width,
                } => Some([
                    (Wire::sym(top).map(i64::from), len(height)),
                    (Wire::sym(left).map(i64::from), len(width)),
                ]),
                ViewOp::CropClip {
                    top,
                    left,
                    height,
                    width,
                } => Some([(Wire::sym(top), len(height)), (Wire::sym(left), len(width))]),
                ViewOp::CropHalo { .. } => {
                    let known = |(origin, len): (i64, Option<u64>)| {
                        (Sym::Known(origin), len.map(|n| Sym::Known(n as usize)))
                    };
                    op.halo_window().map(|halo| halo.read.map(known))
                }
                ViewOp::CropPad { .. }
                | ViewOp::Transpose { .. }
                | ViewOp::Reshape { .. }
                | ViewOp::Flip { .. }
                | ViewOp::ChannelSelect { .. }
                | ViewOp::Squeeze { .. }
                | ViewOp::ExpandDims { .. }
                | ViewOp::Slice { .. }
                | ViewOp::Rotate90
                | ViewOp::Rotate180
                | ViewOp::Rotate270 => None,
            }
        }
        let (Some(this), Some(earlier)) = (window(self), window(earlier)) else {
            return false;
        };
        this.iter()
            .zip(&earlier)
            .all(|((origin, len), (from, kept))| {
                let Sym::Known(origin) = *origin else {
                    return false;
                };
                if origin > 0 {
                    return false;
                }
                match (len, kept, from) {
                    // To the end of whatever `earlier` kept.
                    (None, _, _) => true,
                    (Some(Sym::Known(len)), Some(Sym::Known(kept)), Sym::Known(from)) => {
                        // The most `earlier` can keep: its extent, less what a
                        // negative origin puts before the input.
                        let (Ok(len), Ok(kept)) = (i64::try_from(*len), i64::try_from(*kept))
                        else {
                            return false;
                        };
                        origin + len >= kept + (*from).min(0)
                    }
                    (Some(_), _, _) => false,
                }
            })
    }
}

impl<M: Mode> ViewOp<M> {
    /// Refuse a parameter combination no row can execute. A view op's
    /// parameters are independent (a permutation is checked against the
    /// input's rank by `validate`), but for the halo of a `crop`, whose
    /// window has no negative offset.
    pub fn check(&self) -> Result<(), String> {
        match self {
            ViewOp::CropHalo { .. } if self.halo_window().is_none() => {
                Err("crop_halo: a window that is not clipped starts inside its input".into())
            }
            ViewOp::Crop { .. }
            | ViewOp::CropClip { .. }
            | ViewOp::CropHalo { .. }
            | ViewOp::CropPad { .. }
            | ViewOp::Transpose { .. }
            | ViewOp::Reshape { .. }
            | ViewOp::Flip { .. }
            | ViewOp::ChannelSelect { .. }
            | ViewOp::Squeeze { .. }
            | ViewOp::ExpandDims { .. }
            | ViewOp::Slice { .. }
            | ViewOp::Rotate90
            | ViewOp::Rotate180
            | ViewOp::Rotate270 => Ok(()),
        }
    }

    /// How this op's output shape follows from its input — the one
    /// definition, read on the `Wire` op at plan time and on the `Exec` op at
    /// execution.
    pub fn shape(&self) -> OpShape {
        let known = |v: &[usize]| v.iter().map(|&n| Sym::Known(n)).collect();
        match self {
            ViewOp::Crop {
                top,
                left,
                height,
                width,
            } => OpShape::Crop {
                start: vec![size::<M>(top), size::<M>(left), Sym::Known(0)],
                len: vec![
                    height.as_ref().map(size::<M>),
                    width.as_ref().map(size::<M>),
                    None,
                ],
            },
            ViewOp::CropClip {
                top,
                left,
                height,
                width,
            } => OpShape::ClipWindow {
                start: [M::sym(top), M::sym(left)],
                len: [
                    height.as_ref().map(size::<M>),
                    width.as_ref().map(size::<M>),
                ],
            },
            ViewOp::CropHalo { .. } => {
                let read = self.halo_window().expect("a checked window").read;
                OpShape::ClipWindow {
                    start: read.map(|(origin, _)| Sym::Known(origin)),
                    len: read.map(|(_, len)| len.map(|n| Sym::Known(n as usize))),
                }
            }
            ViewOp::CropPad { height, width, .. } => OpShape::SetHw {
                h: size::<M>(height),
                w: size::<M>(width),
            },
            ViewOp::Transpose { axes } => OpShape::Transpose(axes_of::<M>(axes)),
            ViewOp::Reshape { shape } => OpShape::Fixed(shape.iter().map(size::<M>).collect()),
            ViewOp::Flip { .. } | ViewOp::Rotate180 => OpShape::Preserve,
            // One entry per input axis, as `ViewBuffer::slice` produces. An
            // `end` of `usize::MAX` is "to the end of this axis".
            ViewOp::Slice { start, end } => OpShape::Crop {
                start: known(start),
                len: start
                    .iter()
                    .zip(end)
                    .map(|(&s, &e)| (e != usize::MAX).then(|| Sym::Known(e.saturating_sub(s))))
                    .collect(),
            },
            ViewOp::Rotate90 | ViewOp::Rotate270 => OpShape::SwapHw,
            ViewOp::ChannelSelect { keepdims, .. } => match M::lit(keepdims) {
                true => OpShape::SingleChannel,
                false => OpShape::DropChannelAxis,
            },
            ViewOp::Squeeze { axis } => OpShape::RemoveAxis(M::lit(axis) as isize),
            ViewOp::ExpandDims { axis } => OpShape::InsertAxis(M::lit(axis) as isize),
        }
    }

    /// The position of a squeeze's or expand_dims' axis in an input of
    /// `rank`, its sign resolved (`None` outside the rank).
    pub fn axis_position(&self, rank: usize) -> Option<usize> {
        match self {
            ViewOp::Squeeze { axis } => resolve_axis(M::lit(axis) as isize, rank),
            ViewOp::ExpandDims { axis } => resolve_axis(M::lit(axis) as isize, rank + 1),
            ViewOp::Crop { .. }
            | ViewOp::CropClip { .. }
            | ViewOp::CropHalo { .. }
            | ViewOp::CropPad { .. }
            | ViewOp::Transpose { .. }
            | ViewOp::Reshape { .. }
            | ViewOp::Flip { .. }
            | ViewOp::ChannelSelect { .. }
            | ViewOp::Slice { .. }
            | ViewOp::Rotate90
            | ViewOp::Rotate180
            | ViewOp::Rotate270 => None,
        }
    }
}

/// A crop's `(start, end)` bounds, one per axis.
pub type Window = (Vec<Sym<usize>>, Vec<Sym<usize>>);

impl<M: Mode> ViewOp<M> {
    /// The window a crop or slice keeps: `start..end` per axis, `usize::MAX`
    /// running to the end of that axis; a bound a per-row value sets is
    /// `PerRow`.
    pub fn window_of(&self) -> Option<Window> {
        match self {
            ViewOp::Crop {
                top,
                left,
                height,
                width,
            } => {
                let (top, left) = (size::<M>(top), size::<M>(left));
                let end_of = |origin: Sym<usize>, extent: &Option<M::V<u32>>| match extent {
                    None => Sym::Known(usize::MAX),
                    Some(extent) => match (origin, size::<M>(extent)) {
                        (Sym::Known(o), Sym::Known(e)) => Sym::Known(o + e),
                        _ => Sym::PerRow,
                    },
                };
                Some((
                    vec![top, left, Sym::Known(0)],
                    vec![
                        end_of(top, height),
                        end_of(left, width),
                        Sym::Known(usize::MAX),
                    ],
                ))
            }
            ViewOp::Slice { start, end } => Some((
                start.iter().map(|&s| Sym::Known(s)).collect(),
                end.iter().map(|&e| Sym::Known(e)).collect(),
            )),
            ViewOp::CropClip { .. }
            | ViewOp::CropHalo { .. }
            | ViewOp::CropPad { .. }
            | ViewOp::Transpose { .. }
            | ViewOp::Reshape { .. }
            | ViewOp::Flip { .. }
            | ViewOp::ChannelSelect { .. }
            | ViewOp::Squeeze { .. }
            | ViewOp::ExpandDims { .. }
            | ViewOp::Rotate90
            | ViewOp::Rotate180
            | ViewOp::Rotate270 => None,
        }
    }

    /// The axes of a transpose or flip, as the kernels index them.
    pub fn axes(&self) -> Vec<usize> {
        match self {
            ViewOp::Transpose { axes } | ViewOp::Flip { axes, .. } => axes_of::<M>(axes),
            ViewOp::Crop { .. }
            | ViewOp::CropClip { .. }
            | ViewOp::CropHalo { .. }
            | ViewOp::CropPad { .. }
            | ViewOp::Reshape { .. }
            | ViewOp::ChannelSelect { .. }
            | ViewOp::Squeeze { .. }
            | ViewOp::ExpandDims { .. }
            | ViewOp::Slice { .. }
            | ViewOp::Rotate90
            | ViewOp::Rotate180
            | ViewOp::Rotate270 => Vec::new(),
        }
    }
}

impl ViewOp {
    /// The window a crop or slice keeps (every bound known at execution).
    pub fn window(&self) -> Option<(Vec<usize>, Vec<usize>)> {
        let (start, end) = self.window_of()?;
        let known = |v: Vec<Sym<usize>>| -> Vec<usize> {
            v.into_iter()
                .map(|s| s.known().expect("an executed op's values are known"))
                .collect()
        };
        Some((known(start), known(end)))
    }

    /// A transpose by `perm`.
    pub fn transpose(perm: &[usize]) -> Self {
        ViewOp::Transpose {
            axes: perm.iter().map(|&a| a as u32).collect(),
        }
    }

    /// A flip of `axes`.
    pub fn flip(axes: &[usize]) -> Self {
        ViewOp::Flip {
            axes: axes.iter().map(|&a| a as u32).collect(),
            when: true,
        }
    }
}

#[deny(clippy::wildcard_enum_match_arm)]
impl<M: Mode> Op for ViewOp<M> {
    /// `Any`: a view only re-strides or re-labels the buffer, so no element is
    /// read and every dtype passes through.
    fn accepted_input_dtypes(&self) -> DTypeCategory {
        DTypeCategory::Any
    }

    /// `None`: zero-copy, so there is no computation to carry out in another dtype.
    fn working_dtype(&self) -> Option<DType> {
        None
    }

    fn validate(
        &self,
        input_shapes: &[&[crate::ops::Dim]],
        input_dtypes: &[crate::PlannedDType],
    ) -> Result<(), crate::ops::validation::ValidationError> {
        use crate::ops::validation::{require_axes, ValidationError};
        let shape = input_shapes[0];
        match self {
            ViewOp::Transpose { .. } => {
                let perm = self.axes();
                let mut seen = vec![false; shape.len()];
                let is_permutation = perm.len() == shape.len()
                    && perm
                        .iter()
                        .all(|&a| a < seen.len() && !std::mem::replace(&mut seen[a], true));
                if is_permutation {
                    Ok(())
                } else {
                    Err(ValidationError::NotAPermutation {
                        axes: perm,
                        ndim: shape.len(),
                    })
                }
            }
            // A reshape that changes the element count would describe memory
            // the buffer does not own.
            ViewOp::Reshape { shape: new } => {
                // A per-row dimension is checked per row.
                let Some(new) = new
                    .iter()
                    .map(|d| known::<M, u32>(d).map(|d| d as usize))
                    .collect::<Option<Vec<usize>>>()
                else {
                    return Ok(());
                };
                // An unknown input size is checked per row.
                let Some(have) = shape.iter().map(|d| d.known()).product::<Option<usize>>() else {
                    return Ok(());
                };
                let want = new.iter().product::<usize>();
                if have == want {
                    Ok(())
                } else {
                    Err(ValidationError::InvalidParameter {
                        param: "shape".to_string(),
                        reason: format!(
                            "cannot reshape {} ({have} elements) to {new:?} ({want} elements)",
                            crate::ops::shape_rule::show_dims(shape)
                        ),
                    })
                }
            }
            ViewOp::Flip { .. } => {
                let axes = self.axes();
                require_axes(shape, &axes)?;
                match (1..axes.len()).find(|&i| axes[..i].contains(&axes[i])) {
                    Some(i) => Err(ValidationError::InvalidParameter {
                        param: "axes".to_string(),
                        reason: format!("{axes:?} names axis {} twice", axes[i]),
                    }),
                    None => Ok(()),
                }
            }
            ViewOp::CropHalo { .. } => {
                let asked = self.halo_window().expect("a checked window").asked;
                asked.validate(input_shapes, input_dtypes)
            }
            // Any window of the image plane, inside it or not.
            ViewOp::CropPad { .. } => crate::ops::validation::require_hw_or_hwc(shape),
            ViewOp::CropClip {
                top,
                left,
                height,
                width,
            } => {
                // A clip must keep something of the image plane.
                crate::ops::validation::require_hw_or_hwc(shape)?;
                let axes = [(top, height), (left, width)];
                for (axis, (origin, extent)) in axes.into_iter().enumerate() {
                    let dim = shape.get(axis).and_then(|d| d.known());
                    let extent = extent.as_ref().map(|e| known::<M, u32>(e));
                    let (Some(dim), Some(origin), Some(extent)) = (
                        dim,
                        known::<M, i64>(origin),
                        extent.map_or(Some(None), |e| e.map(Some)),
                    ) else {
                        continue;
                    };
                    let (lo, hi, _, _) = place_axis(origin, extent.map(u64::from), dim);
                    if lo == hi {
                        let end = extent.map_or("end".to_string(), |e| {
                            (i128::from(origin) + i128::from(e)).to_string()
                        });
                        return Err(ValidationError::InvalidParameter {
                            param: "window".to_string(),
                            reason: format!(
                                "crop window {origin}..{end} on axis {axis} lies entirely \
                                 outside the input of shape {}",
                                crate::ops::shape_rule::show_dims(shape)
                            ),
                        });
                    }
                }
                Ok(())
            }
            ViewOp::Crop { .. } | ViewOp::Slice { .. } => {
                let (start, end) = self.window_of().expect("a crop or slice has a window");
                if start.len() < shape.len() || end.len() < shape.len() {
                    return Err(ValidationError::ShapeRequirement {
                        requirement: "crop bounds for every axis of the input",
                        got: shape.to_vec(),
                    });
                }
                // An `end` of `usize::MAX` is "to the end of this axis". Any
                // other bound past the axis is a window outside the input:
                // rejected rather than clamped, since clamping returns a
                // smaller region than the caller asked for.
                // A bound a per-row value sets is checked per row.
                // Each axis whose size is known; an unknown one is checked
                // per row.
                for (axis, dim) in shape.iter().enumerate() {
                    let Some(dim) = dim.known() else { continue };
                    let (s, e) = (start[axis].known(), end[axis].known());
                    let past_end = |e: usize| e != usize::MAX && e > dim;
                    if s.is_some_and(|s| s > dim) || e.is_some_and(past_end) {
                        let text = |b: Option<usize>| match b {
                            Some(usize::MAX) => "end".to_string(),
                            Some(b) => b.to_string(),
                            None => "<per-row>".to_string(),
                        };
                        // Unsigned arithmetic in polars (`UInt32` - n) wraps
                        // below zero to ~2^32 before the value reaches here.
                        let wrapped = [s, e]
                            .into_iter()
                            .flatten()
                            .any(|b| b != usize::MAX && b >= 1 << 31);
                        let hint = if wrapped {
                            "; a bound near 2^32 is usually an unsigned subtraction that \
                             wrapped below zero in polars: compute offsets as Int64"
                        } else {
                            ""
                        };
                        let (s, end_text) = (text(s), text(e));
                        return Err(ValidationError::InvalidParameter {
                            param: "window".to_string(),
                            reason: format!(
                                "crop window {s}..{end_text} on axis {axis} lies outside the \
                                 input of shape {}{hint}",
                                crate::ops::shape_rule::show_dims(shape)
                            ),
                        });
                    }
                }
                Ok(())
            }
            ViewOp::Squeeze { axis } | ViewOp::ExpandDims { axis } => {
                let axis = M::lit(axis);
                let Some(at) = self.axis_position(shape.len()) else {
                    let (what, positions) = match self {
                        ViewOp::Squeeze { .. } => ("an axis", shape.len()),
                        ViewOp::Crop { .. }
                        | ViewOp::CropClip { .. }
                        | ViewOp::CropHalo { .. }
                        | ViewOp::CropPad { .. }
                        | ViewOp::Transpose { .. }
                        | ViewOp::Reshape { .. }
                        | ViewOp::Flip { .. }
                        | ViewOp::ChannelSelect { .. }
                        | ViewOp::ExpandDims { .. }
                        | ViewOp::Slice { .. }
                        | ViewOp::Rotate90
                        | ViewOp::Rotate180
                        | ViewOp::Rotate270 => ("a position", shape.len() + 1),
                    };
                    return Err(ValidationError::InvalidParameter {
                        param: "axis".to_string(),
                        reason: format!(
                            "axis {axis} is not {what} of a buffer of shape {} (valid: {}..{})",
                            crate::ops::shape_rule::show_dims(shape),
                            -(positions as i64),
                            positions
                        ),
                    });
                };
                // An unknown size is checked per row.
                match (self, shape.get(at).and_then(|d| d.known())) {
                    (ViewOp::Squeeze { .. }, Some(n)) if n != 1 => {
                        Err(ValidationError::InvalidParameter {
                            param: "axis".to_string(),
                            reason: format!(
                                "only an axis of size 1 can be removed; axis {axis} of {} has \
                                 size {n}",
                                crate::ops::shape_rule::show_dims(shape)
                            ),
                        })
                    }
                    _ => Ok(()),
                }
            }
            // Image rotations: a [H, W] or [H, W, C] buffer. Anything else was
            // returned unchanged or rotated over the wrong axes.
            ViewOp::Rotate90 | ViewOp::Rotate180 | ViewOp::Rotate270 => {
                crate::ops::validation::require_hw_or_hwc(shape)
            }
            // A per-row index is checked per row; the rank is checked now.
            // A per-row index or an unknown channel count is checked per row;
            // the rank is checked now.
            ViewOp::ChannelSelect { index, .. } => match (known::<M, u32>(index), shape) {
                (Some(index), [_, _, c]) if c.known().is_none_or(|c| (index as usize) < c) => {
                    Ok(())
                }
                (Some(0), [_, _]) | (None, [_, _] | [_, _, _]) => Ok(()),
                (index, _) => {
                    let shape = crate::ops::shape_rule::show_dims(shape);
                    Err(ValidationError::InvalidParameter {
                        param: "index".to_string(),
                        reason: match index {
                            Some(index) => format!("channel {index} of a buffer of shape {shape}"),
                            None => format!("a channel of a buffer of shape {shape}"),
                        },
                    })
                }
            },
        }
    }

    fn name(&self) -> &'static str {
        match self {
            ViewOp::Transpose { .. } => "Transpose",
            ViewOp::Reshape { .. } => "Reshape",
            ViewOp::Flip { .. } => "Flip",
            ViewOp::Crop { .. } | ViewOp::Slice { .. } => "Crop",
            ViewOp::CropClip { .. } => "CropClip",
            // Named in a refusal, which is the window's it was made from.
            ViewOp::CropHalo { clip, .. } => match M::lit(clip) {
                true => "CropClip",
                false => "Crop",
            },
            ViewOp::CropPad { .. } => "CropPad",
            ViewOp::Rotate90 => "Rotate90",
            ViewOp::Rotate180 => "Rotate180",
            ViewOp::Rotate270 => "Rotate270",
            ViewOp::ChannelSelect { .. } => "ChannelSelect",
            ViewOp::Squeeze { .. } => "Squeeze",
            ViewOp::ExpandDims { .. } => "ExpandDims",
        }
    }

    fn shape(&self) -> OpShape {
        ViewOp::shape(self)
    }

    fn output_dtype_rule(&self) -> OutputDTypeRule {
        // View ops (transpose, reshape, flip, crop, channel_select, rotate90)
        // only rearrange existing elements — the dtype is always preserved.
        OutputDTypeRule::PreserveInput
    }

    fn memory_effect(&self) -> MemoryEffect {
        match self {
            // A reshape reinterprets row-major order, so a flipped, transposed
            // or narrowed view is packed first (as NumPy's reshape copies).
            ViewOp::Reshape { .. } => MemoryEffect::ViewOfContiguous,
            // It executes as a slice and the `pad` op, whose packed rows it
            // reads (`ImageOpKind::Pad`'s effect).
            ViewOp::CropPad { .. } => MemoryEffect::RequiresDenseRows,
            ViewOp::Crop { .. }
            | ViewOp::CropClip { .. }
            | ViewOp::CropHalo { .. }
            | ViewOp::Transpose { .. }
            | ViewOp::Flip { .. }
            | ViewOp::ChannelSelect { .. }
            | ViewOp::Squeeze { .. }
            | ViewOp::ExpandDims { .. }
            | ViewOp::Slice { .. }
            | ViewOp::Rotate90
            | ViewOp::Rotate180
            | ViewOp::Rotate270 => MemoryEffect::View,
        }
    }

    fn identity_rule(&self) -> IdentityRule {
        match self {
            // A padded crop's shape is its window's size wherever the window
            // sits, so a preserved shape does not say the data stayed put
            // (`top=-1` shifts the image down a row at the same size).
            ViewOp::CropPad { .. } => IdentityRule::Never,
            // A full-frame crop at the origin, or a same-shape reshape (a
            // row-major no-op), moves no data; `OpShape::preserves` decides
            // whether this one is. A clipped window keeps the shape only by
            // covering the whole input.
            ViewOp::Crop { .. }
            | ViewOp::CropClip { .. }
            | ViewOp::CropHalo { .. }
            | ViewOp::Slice { .. }
            | ViewOp::Reshape { .. } => IdentityRule::WhenShapePreserved,
            // Flip/transpose/rotate/channel-select move pixels or drop an axis
            // even when the shape is preserved (a square transpose, a 180°
            // rotate), so none is ever a no-op; a squeeze or expand_dims
            // always changes the rank.
            ViewOp::Squeeze { .. }
            | ViewOp::ExpandDims { .. }
            | ViewOp::Transpose { .. }
            | ViewOp::Flip { .. }
            | ViewOp::Rotate90
            | ViewOp::Rotate180
            | ViewOp::Rotate270
            | ViewOp::ChannelSelect { .. } => IdentityRule::Never,
        }
    }

    fn is_spatial_window(&self) -> bool {
        match self {
            // A wire crop, clipped or not, with a halo or not, narrows only the
            // H/W plane: a window. A padded one also fills outside the input, which a
            // pointwise op moved ahead of it would not see: not a window.
            ViewOp::Crop { .. } | ViewOp::CropClip { .. } | ViewOp::CropHalo { .. } => true,
            ViewOp::CropPad { .. } => false,
            // A slice is a window only when it narrows the H/W plane and
            // leaves every further axis whole (`start == 0`, the `usize::MAX`
            // end); one that slices the channel axis would not commute with a
            // channel-changing pointwise op.
            ViewOp::Slice { start, end } => {
                start.iter().skip(2).all(|&s| s == 0)
                    && end.iter().skip(2).all(|&e| e == usize::MAX)
            }
            // Reshape/transpose/flip/rotate/channel-select/squeeze/expand_dims
            // are not H/W crops.
            ViewOp::Squeeze { .. }
            | ViewOp::ExpandDims { .. }
            | ViewOp::Transpose { .. }
            | ViewOp::Reshape { .. }
            | ViewOp::Flip { .. }
            | ViewOp::Rotate90
            | ViewOp::Rotate180
            | ViewOp::Rotate270
            | ViewOp::ChannelSelect { .. } => false,
        }
    }

    fn spatial_dependency(&self) -> SpatialDependency {
        match self {
            // Picks a channel at the same (y, x) — spatially the identity.
            ViewOp::ChannelSelect { .. } => SpatialDependency::Pointwise,
            // Permute/reshape/flip/crop/rotate all remap coordinates (crop
            // offsets the origin; transpose/reshape/rotate move axes), and
            // a squeeze or expand_dims at the front moves H and W.
            ViewOp::Squeeze { .. }
            | ViewOp::ExpandDims { .. }
            | ViewOp::Transpose { .. }
            | ViewOp::Reshape { .. }
            | ViewOp::Flip { .. }
            | ViewOp::Crop { .. }
            | ViewOp::CropClip { .. }
            | ViewOp::CropHalo { .. }
            | ViewOp::CropPad { .. }
            | ViewOp::Slice { .. }
            | ViewOp::Rotate90
            | ViewOp::Rotate180
            | ViewOp::Rotate270 => SpatialDependency::geometric(),
        }
    }

    fn refusal(&self) -> Refusal {
        match self {
            // A channel the input does not have: its layout.
            ViewOp::ChannelSelect { .. } => Refusal::OnLayout,
            // A window, an axis or an element count the input's sizes must
            // allow.
            ViewOp::Squeeze { .. }
            | ViewOp::ExpandDims { .. }
            | ViewOp::Transpose { .. }
            | ViewOp::Reshape { .. }
            | ViewOp::Flip { .. }
            | ViewOp::Crop { .. }
            | ViewOp::CropClip { .. }
            | ViewOp::CropHalo { .. }
            | ViewOp::CropPad { .. }
            | ViewOp::Slice { .. }
            | ViewOp::Rotate90
            | ViewOp::Rotate180
            | ViewOp::Rotate270 => Refusal::OnContent,
        }
    }

    fn infer_strides(&self, input_shape: &[usize], input_strides: &[isize]) -> Option<Vec<isize>> {
        match self {
            ViewOp::Transpose { .. } => {
                Some(self.axes().iter().map(|&i| input_strides[i]).collect())
            }
            ViewOp::Reshape { .. } => {
                // Reshape as a view operation defers stride calculation to runtime/planner
                // since we need to verify contiguity with the actual DType.
                // Both contiguous and non-contiguous cases return None here.
                None
            }
            ViewOp::Flip { when, .. } if M::sym(when).known() == Some(false) => {
                Some(input_strides.to_vec())
            }
            ViewOp::Flip { .. } => {
                let mut new_strides = input_strides.to_vec();
                for axis in self.axes() {
                    new_strides[axis] = -new_strides[axis];
                }
                Some(new_strides)
            }
            ViewOp::CropPad { .. } => None,
            ViewOp::Crop { .. }
            | ViewOp::CropClip { .. }
            | ViewOp::CropHalo { .. }
            | ViewOp::Slice { .. } => Some(input_strides.to_vec()),
            ViewOp::Rotate90 => {
                if input_strides.len() >= 2 {
                    let mut new_strides = input_strides.to_vec();
                    new_strides.swap(0, 1);
                    new_strides[1] = -new_strides[1];
                    Some(new_strides)
                } else {
                    Some(input_strides.to_vec())
                }
            }
            ViewOp::Rotate180 => {
                if input_strides.len() >= 2 {
                    let mut new_strides = input_strides.to_vec();
                    new_strides[0] = -new_strides[0];
                    new_strides[1] = -new_strides[1];
                    Some(new_strides)
                } else {
                    Some(input_strides.to_vec())
                }
            }
            ViewOp::Rotate270 => {
                if input_strides.len() >= 2 {
                    let mut new_strides = input_strides.to_vec();
                    new_strides.swap(0, 1);
                    new_strides[0] = -new_strides[0];
                    Some(new_strides)
                } else {
                    Some(input_strides.to_vec())
                }
            }
            // As `ViewBuffer::remove_axis`/`insert_axis` lay them out.
            ViewOp::Squeeze { .. } => {
                let at = self.axis_position(input_strides.len())?;
                let mut strides = input_strides.to_vec();
                strides.remove(at);
                Some(strides)
            }
            ViewOp::ExpandDims { .. } => {
                let at = self.axis_position(input_strides.len())?;
                // Past the last axis a packed layout steps one element, the
                // last axis's stride when it is packed; with no axis there is
                // no element size to read, and the output is packed anew.
                let stride = match input_shape.get(at) {
                    Some(&n) => input_strides[at] * n as isize,
                    None => *input_strides.last()?,
                };
                let mut strides = input_strides.to_vec();
                strides.insert(at, stride);
                Some(strides)
            }
            ViewOp::ChannelSelect { keepdims, .. } => {
                // The channel axis kept (size 1, any stride) or dropped.
                if input_strides.len() >= 3 && !M::lit(keepdims) {
                    Some(input_strides[..2].to_vec())
                } else {
                    Some(input_strides.to_vec())
                }
            }
        }
    }
}

/// Applies a view operation to a buffer.
pub fn apply_view(buf: ViewBuffer, op: ViewOp) -> ViewBuffer {
    if let Some((start, end)) = op.window() {
        return buf.slice(&start, &end);
    }
    match op {
        ViewOp::Transpose { .. } => buf.permute(&op.axes()),
        // The planner packs a reshape's input (`MemoryEffect::ViewOfContiguous`);
        // `ViewBuffer::reshape` refuses a strided one in every build.
        ViewOp::Reshape { shape } => buf.reshape(
            shape
                .iter()
                .map(|&d| d as usize)
                .collect::<crate::core::layout::Dims>(),
        ),
        ViewOp::Flip { when: false, .. } => buf,
        ViewOp::Flip { .. } => buf.flip(&op.axes()),
        // A crop and a slice are their window (above). `ViewExpr::apply_op`
        // places a clipped or padded crop in its input as a slice (and a
        // padded one's `pad`), so neither reaches here.
        ViewOp::Crop { .. } | ViewOp::Slice { .. } => {
            unreachable!("a crop or slice runs as its window above")
        }
        ViewOp::CropClip { .. } | ViewOp::CropHalo { .. } | ViewOp::CropPad { .. } => {
            unreachable!("clipped and padded crops are placed as slices by ViewExpr::apply_op")
        }
        ViewOp::Rotate90 => {
            // Rotate90: transpose [1,0] then flip axis 1 (width)
            // For HWC layout: transpose swaps H and W, then flip W
            let shape = buf.shape();
            if shape.len() < 2 {
                return buf; // Can't rotate 1D or 0D
            }
            let perm = if shape.len() == 2 {
                vec![1, 0] // [H, W] -> [W, H]
            } else {
                vec![1, 0, 2] // [H, W, C] -> [W, H, C]
            };
            let transposed = buf.permute(&perm);
            transposed.flip(&[1]) // Flip width axis
        }
        ViewOp::Rotate180 => {
            // Rotate180: flip both height (axis 0) and width (axis 1)
            buf.flip(&[0, 1])
        }
        ViewOp::Rotate270 => {
            // Rotate270: transpose [1,0] then flip axis 0 (height)
            // For HWC layout: transpose swaps H and W, then flip H
            let shape = buf.shape();
            if shape.len() < 2 {
                return buf; // Can't rotate 1D or 0D
            }
            let perm = if shape.len() == 2 {
                vec![1, 0] // [H, W] -> [W, H]
            } else {
                vec![1, 0, 2] // [H, W, C] -> [W, H, C]
            };
            let transposed = buf.permute(&perm);
            transposed.flip(&[0]) // Flip height axis
        }
        ViewOp::Squeeze { .. } => {
            let at = op.axis_position(buf.shape().len());
            buf.remove_axis(at.expect("a validated squeeze names an axis"))
        }
        ViewOp::ExpandDims { .. } => {
            let at = op.axis_position(buf.shape().len());
            buf.insert_axis(at.expect("a validated expand_dims names a position"))
        }
        ViewOp::ChannelSelect { index, keepdims } => {
            let index = index as usize;
            let shape = buf.shape();
            if shape.len() != 3 {
                return buf;
            }
            let h = shape[0];
            let w = shape[1];
            // A view, as declared (`MemoryEffect::View`, `infer_strides`): the
            // channel's [H, W, 1] slice, its size-1 axis dropped unless kept.
            // An op that needs packed rows gets them from the planner.
            let sliced = buf.slice(&[0, 0, index], &[h, w, index + 1]);
            if keepdims {
                sliced
            } else {
                sliced.remove_axis(2)
            }
        }
    }
}
