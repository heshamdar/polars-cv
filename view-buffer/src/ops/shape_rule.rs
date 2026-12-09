//! [`OpShape`]: how an operation's output shape follows from its inputs — the
//! one authority for shape arithmetic, rank and channel count alike.
//!
//! Execution evaluates it on known sizes ([`OpShape::concrete`]); the planner
//! symbolically ([`OpShape::dims`], [`Dim`], [`Sym`]), with a per-row
//! parameter as [`Sym::PerRow`]. The output rank is the length of that shape
//! ([`OpShape::rank`]) and the channel count its axis 2, so neither is declared
//! a second time beside it.

/// One dimension of a shape at plan time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Dim {
    /// A size known before execution.
    Known(usize),
    /// The unknown size of input axis `k`, carried through unchanged: an output
    /// axis reading `Input(k)` is provably that input axis's size, which is
    /// what lets the planner prove an op preserves an unknown shape.
    Input(usize),
    /// Not knowable before execution: it rests on data, a per-row parameter, or
    /// arithmetic on an unknown size.
    Unknown,
}

/// One input's shape as the plan holds it, for [`OpShape::dims_over`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PlannedInput<'a> {
    /// The rank is known: one entry per axis.
    Ranked(&'a [Dim]),
    /// The rank is not: the sizes of the leading axes the input has, if it
    /// has them (`None` unknown).
    Unranked(&'a [Option<usize>]),
}

impl PlannedInput<'_> {
    fn rank(&self) -> Option<usize> {
        match self {
            PlannedInput::Ranked(dims) => Some(dims.len()),
            PlannedInput::Unranked(_) => None,
        }
    }
}

/// A shape as sizes, every one known (execution's view of a buffer).
pub fn known_dims(shape: &[usize]) -> Vec<Dim> {
    shape.iter().map(|&n| Dim::Known(n)).collect()
}

/// A shape rendered for a message: `[16, ?, 3]`, `?` for an unknown size.
pub fn show_dims(dims: &[Dim]) -> String {
    let sizes: Vec<String> = dims
        .iter()
        .map(|d| d.known().map_or_else(|| "?".to_string(), |n| n.to_string()))
        .collect();
    format!("[{}]", sizes.join(", "))
}

impl Dim {
    /// The size, when known.
    pub fn known(self) -> Option<usize> {
        match self {
            Dim::Known(n) => Some(n),
            Dim::Input(_) | Dim::Unknown => None,
        }
    }

    /// `f` of a known size; anything else is unknown.
    fn map(self, f: impl FnOnce(usize) -> usize) -> Dim {
        self.known().map_or(Dim::Unknown, |n| Dim::Known(f(n)))
    }

    /// This size plus `amount`. Adding a known zero keeps an `Input` symbol, so
    /// a zero pad is provably shape-preserving over an unknown shape.
    fn plus(self, amount: Sym<usize>) -> Dim {
        match amount {
            Sym::Known(0) => self,
            Sym::Known(a) => self.map(|n| n + a),
            Sym::PerRow => Dim::Unknown,
        }
    }
}

/// A shape-determining parameter at plan time: its value, or `PerRow` when a
/// per-row expression supplies it (known only once a row executes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sym<T> {
    Known(T),
    PerRow,
}

impl<T> Sym<T> {
    /// The value transformed, or still per-row.
    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> Sym<U> {
        match self {
            Sym::Known(v) => Sym::Known(f(v)),
            Sym::PerRow => Sym::PerRow,
        }
    }

    /// The value, when known.
    pub fn known(self) -> Option<T> {
        match self {
            Sym::Known(v) => Some(v),
            Sym::PerRow => None,
        }
    }
}

impl Sym<usize> {
    fn dim(self) -> Dim {
        self.known().map_or(Dim::Unknown, Dim::Known)
    }
}

/// How an operation's output shape follows from its input shapes — the one
/// authority for shape arithmetic. Execution evaluates it on known sizes
/// ([`OpShape::concrete`]); the planner on symbolic ones ([`OpShape::dims`]),
/// with a per-row parameter as [`Sym::PerRow`] rather than a placeholder value.
///
/// "H/W" are dimensions 0 and 1; the geometric variants leave a rank below 2
/// unchanged and carry every axis past the second through.
#[derive(Debug, Clone, PartialEq)]
pub enum OpShape {
    /// The input shape, unchanged.
    Preserve,
    /// Exactly this shape, whatever the input (a hash, a histogram, a canvas,
    /// a reshape target).
    Fixed(Vec<Sym<usize>>),
    /// Not knowable before execution (a data-dependent length).
    Dynamic,
    /// `[H, W, C]` → `[H, W, 1]`; `[H, W]` unchanged. No other rank has an
    /// output (the ops refuse it).
    SingleChannel,
    /// A colour conversion to `channels` colour channels, plus one when the
    /// input carries alpha (2 or 4 channels). A rank-2 input gains a channel
    /// axis unless the target is gray. No rank but 2 or 3 has an output.
    ColorChannels { channels: usize, to_gray: bool },
    /// `[H, W, C]` → `[H, W]`; `[H, W]` unchanged. No other rank has an
    /// output.
    DropChannelAxis,
    /// A single-channel `[H, W]` or `[H, W, 1]` → `[H, W, k]` (a palette
    /// lookup). No other shape has an output.
    ExpandChannels(usize),
    /// H and W swap.
    SwapHw,
    /// H and W swap on some rows and not others (a per-row lattice rotation):
    /// known only for a square input.
    MaybeSwapHw,
    /// The bounding box of the input rotated by `angle` degrees.
    RotateExpand(Sym<f32>),
    /// H/W set to `(h, w)`.
    SetHw { h: Sym<usize>, w: Sym<usize> },
    /// H/W scaled by `(sy, sx)`, rounded.
    ScaleHw { sy: Sym<f32>, sx: Sym<f32> },
    /// H set to `h`, W following the aspect ratio.
    HeightTo(Sym<usize>),
    /// W set to `w`, H following the aspect ratio.
    WidthTo(Sym<usize>),
    /// The long side scaled to `n`, the other following the aspect ratio.
    LongSideTo(Sym<usize>),
    /// The short side scaled to `n`, the other following the aspect ratio.
    ShortSideTo(Sym<usize>),
    /// H grown by `top + bottom`, W by `left + right`.
    Pad {
        top: Sym<usize>,
        bottom: Sym<usize>,
        left: Sym<usize>,
        right: Sym<usize>,
    },
    /// H/W grown to at least `(h, w)`.
    AtLeastHw { h: Sym<usize>, w: Sym<usize> },
    /// Axis `i` of the output is input axis `perm[i]`.
    Transpose(Vec<usize>),
    /// Axis `i` starts at `start[i]` and keeps `len[i]` elements, or runs to
    /// the end of the axis when `len[i]` is `None`; later axes are kept whole.
    Crop {
        start: Vec<Sym<usize>>,
        len: Vec<Option<Sym<usize>>>,
    },
    /// H and W pooled in `h` x `w` blocks, partial at the far edges:
    /// `ceil(H / h)` x `ceil(W / w)`; later axes kept.
    Blocks { h: Sym<usize>, w: Sym<usize> },
    /// H and W windowed by `start` (which may be negative) and `len` (to the
    /// end when `None`), clipped to the input: the part of the window inside
    /// it ([`place_axis`]). Later axes are kept whole.
    ClipWindow {
        start: [Sym<i64>; 2],
        len: [Option<Sym<usize>>; 2],
    },
    /// Axis `axis` removed (a global reduction when `None`); never below rank 1.
    Reduce { axis: Option<usize> },
    /// The two inputs' one shape: equal ranks, each axis the size whichever
    /// input knows. Different ranks, or two different known sizes, have no
    /// output (nothing broadcasts).
    Elementwise,
    /// Axis `0` removed (counted from the end when negative, as NumPy's
    /// `squeeze(axis=)`): it must be of size 1. No output for an axis outside
    /// the input's rank, or of a known size other than 1.
    RemoveAxis(isize),
    /// A new axis of size 1 at position `0` of the output (counted from the
    /// end when negative, as NumPy's `expand_dims`). No output for a position
    /// outside `-(rank + 1)..=rank`.
    InsertAxis(isize),
    /// The inputs' channel axes joined: each `[H, W]` input brings one
    /// channel and each `[H, W, C]` input its `C`, so the output is
    /// `[H, W, total]` (unknown when any input's count is), H and W being
    /// whichever input knows them. No other rank, and no two inputs of
    /// different known H or W, has an output.
    JoinChannels,
    /// The input's rank as a 1-D vector: `[rank]` (reading the dimensions).
    InputRank,
    /// A canvas of `channels` the size of input `of`'s H and W:
    /// `[H, W, channels]` (a rasterized mask's single channel over another
    /// node, a coordinate grid's `(x, y)` over its own input). No output when
    /// that input has fewer than two axes.
    Canvas { of: usize, channels: usize },
    /// Input `0` with its H and W taken from input `of` (a resize onto
    /// another node's grid): `[H_of, W_of, rest of input 0]`. No output when
    /// either has fewer than two axes.
    HwOf { of: usize },
    /// A stack of `h` x `w` images taken from an `[H, W]` or `[H, W, C]`
    /// input, as many as the row asks for: `[K, h, w]` or `[K, h, w, C]`, K
    /// known only per row. No other rank has an output.
    Stack { h: Sym<usize>, w: Sym<usize> },
}

/// One axis of a window that may reach past its input: `origin` (which may
/// be negative) and `extent` (to the end when `None`) against an axis of
/// `dim`. Returns the in-bounds `lo..hi` and the padding before and after
/// it. The one rule for a window past the edge, read by the shape authority
/// (`OpShape::ClipWindow`) and by execution (`ViewOp::place`) alike.
pub fn place_axis(origin: i64, extent: Option<u64>, dim: usize) -> (usize, usize, u64, u64) {
    // In i128, so an origin at either end of i64 cannot overflow `-origin`
    // or `end - origin`.
    let (origin, dim_i) = (i128::from(origin), dim as i128);
    let end = extent.map_or(dim_i, |e| origin + i128::from(e));
    let lo = origin.clamp(0, dim_i);
    let hi = end.clamp(lo, dim_i);
    let total = end - origin;
    let before = (-origin).clamp(0, total.max(0));
    let after = total - before - (hi - lo);
    (lo as usize, hi as usize, before as u64, after.max(0) as u64)
}

/// `n * t / d` rounded to the nearest integer, a tie up, and at least 1: the
/// one rule for a size derived by keeping an aspect ratio (the `*To`/`*SideTo`
/// resizes here, and letterbox's fit, `ops::image::letterbox_fit`). Computed
/// exactly in integers: an f32 ratio rounded `21 * 31 / 14 = 46.5` to
/// 46.499996 and so down, and nothing kept a size from rounding to 0.
///
/// `d` is an input side and must not be 0: an empty image has no aspect
/// ratio, and its resampling is refused by the contract
/// (`ImageOp::validate`) before any size is derived from it.
pub fn scaled_size(n: usize, t: usize, d: usize) -> usize {
    assert!(d > 0, "scaled_size: no aspect ratio from an empty side");
    let (n, t, d) = (n as u128, t as u128, d as u128);
    (((2 * n * t + d) / (2 * d)) as usize).max(1)
}

/// `n * s` rounded to the nearest integer, a tie up, and at least 1, for a
/// scale factor `s` (`resize_scale`). `n * s` is exact in f64 (an f32 factor
/// has 24 significant bits).
pub fn scaled_by(n: usize, s: f32) -> usize {
    ((n as f64 * f64::from(s) + 0.5).floor() as usize).max(1)
}

/// `axis` as a position among `len`, counted from the end when negative
/// (NumPy's axis convention); `None` outside `-len..len`.
pub fn resolve_axis(axis: isize, len: usize) -> Option<usize> {
    let at = if axis < 0 {
        len.checked_sub(axis.unsigned_abs())?
    } else {
        axis as usize
    };
    (at < len).then_some(at)
}

impl OpShape {
    /// The output shape for `inputs`; `None` when it is not knowable before
    /// execution, or when there is no output — an input of a rank the shape
    /// takes none of (a channel op over a rank-4 buffer). Total: never a
    /// panic. A rank with no output is never stood in for, so a planner
    /// reasoning over every rank an input may have skips it.
    pub fn dims(&self, inputs: &[&[Dim]]) -> Option<Vec<Dim>> {
        let input: &[Dim] = inputs.first().copied().unwrap_or(&[]);
        let hw = |h: Dim, w: Dim| {
            let mut out = input.to_vec();
            if out.len() >= 2 {
                out[0] = h;
                out[1] = w;
            }
            out
        };
        let (in_h, in_w) = match input {
            [h, w, ..] => (*h, *w),
            _ => (Dim::Unknown, Dim::Unknown),
        };
        // Both sizes of an aspect-ratio computation, when known. An empty
        // side has no aspect ratio to keep: resampling it has no output (the
        // resize contracts refuse it), and `scaled_size` would divide by it.
        let known_hw = in_h.known().zip(in_w.known());
        let aspect = |f: &dyn Fn(usize, usize) -> (usize, usize)| match known_hw {
            Some((0, _) | (_, 0)) => None,
            Some((h, w)) => {
                let (oh, ow) = f(h, w);
                Some(hw(Dim::Known(oh), Dim::Known(ow)))
            }
            None => Some(hw(Dim::Unknown, Dim::Unknown)),
        };
        Some(match self {
            OpShape::Preserve => input.to_vec(),
            OpShape::Fixed(shape) => shape.iter().map(|s| s.dim()).collect(),
            OpShape::Dynamic => return None,
            OpShape::SingleChannel => match input {
                [h, w, _] => vec![*h, *w, Dim::Known(1)],
                [_, _] => input.to_vec(),
                _ => return None,
            },
            OpShape::ColorChannels { channels, to_gray } => match input {
                [_, _] if *to_gray => input.to_vec(),
                [h, w] => vec![*h, *w, Dim::Known(*channels)],
                [h, w, c] => {
                    let alpha = |c: usize| usize::from(crate::ops::color::has_alpha(c));
                    vec![*h, *w, c.map(|c| channels + alpha(c))]
                }
                _ => return None,
            },
            OpShape::DropChannelAxis => match input {
                [h, w, _] => vec![*h, *w],
                [_, _] => input.to_vec(),
                _ => return None,
            },
            OpShape::ExpandChannels(k) => match input {
                [h, w] => vec![*h, *w, Dim::Known(*k)],
                [h, w, c] if c.known().is_none_or(|c| c == 1) => vec![*h, *w, Dim::Known(*k)],
                _ => return None,
            },
            OpShape::SwapHw => hw(in_w, in_h),
            OpShape::MaybeSwapHw => match known_hw {
                Some((h, w)) if h == w => input.to_vec(),
                _ => hw(Dim::Unknown, Dim::Unknown),
            },
            OpShape::RotateExpand(angle) => match (known_hw, angle.known()) {
                (Some((h, w)), Some(angle)) => {
                    let (oh, ow) =
                        crate::ops::affine::AffineParams::expanded_size(h, w, angle as f64);
                    hw(Dim::Known(oh), Dim::Known(ow))
                }
                _ => hw(Dim::Unknown, Dim::Unknown),
            },
            OpShape::SetHw { h, w } => hw(h.dim(), w.dim()),
            OpShape::ScaleHw { sy, sx } => {
                let by = |d: Dim, s: Sym<f32>| match s {
                    Sym::Known(s) => d.map(|n| scaled_by(n, s)),
                    Sym::PerRow => Dim::Unknown,
                };
                hw(by(in_h, *sy), by(in_w, *sx))
            }
            OpShape::HeightTo(h) => match h.known() {
                Some(t) => aspect(&|ih, iw| (t, scaled_size(iw, t, ih)))?,
                None => hw(Dim::Unknown, Dim::Unknown),
            }
            .into_iter()
            .enumerate()
            .map(|(i, d)| if i == 0 { h.dim() } else { d })
            .collect(),
            OpShape::WidthTo(w) => match w.known() {
                Some(t) => aspect(&|ih, iw| (scaled_size(ih, t, iw), t))?,
                None => hw(Dim::Unknown, Dim::Unknown),
            }
            .into_iter()
            .enumerate()
            .map(|(i, d)| if i == 1 { w.dim() } else { d })
            .collect(),
            OpShape::LongSideTo(n) | OpShape::ShortSideTo(n) => match n.known() {
                Some(n) => {
                    let long = matches!(self, OpShape::LongSideTo(_));
                    aspect(&|ih, iw| {
                        let side = if long { ih.max(iw) } else { ih.min(iw) };
                        (scaled_size(ih, n, side), scaled_size(iw, n, side))
                    })?
                }
                None => hw(Dim::Unknown, Dim::Unknown),
            },
            OpShape::Pad {
                top,
                bottom,
                left,
                right,
            } => hw(in_h.plus(*top).plus(*bottom), in_w.plus(*left).plus(*right)),
            OpShape::AtLeastHw { h, w } => {
                let at_least = |d: Dim, t: Sym<usize>| match (d.known(), t.known()) {
                    (Some(n), Some(t)) => Dim::Known(n.max(t)),
                    _ => Dim::Unknown,
                };
                hw(at_least(in_h, *h), at_least(in_w, *w))
            }
            OpShape::Transpose(perm) => perm
                .iter()
                .map(|&axis| input.get(axis).copied().unwrap_or(Dim::Unknown))
                .collect(),
            OpShape::Blocks { h, w } => input
                .iter()
                .enumerate()
                .map(|(axis, &d)| {
                    let block = match axis {
                        0 => *h,
                        1 => *w,
                        _ => return d,
                    };
                    match (d.known(), block.known()) {
                        (Some(n), Some(b)) if b > 0 => Dim::Known(n.div_ceil(b)),
                        _ => Dim::Unknown,
                    }
                })
                .collect(),
            OpShape::ClipWindow { start, len } => input
                .iter()
                .enumerate()
                .map(|(axis, &d)| {
                    if axis >= 2 {
                        return d;
                    }
                    let (Some(n), Some(origin)) = (d.known(), start[axis].known()) else {
                        return Dim::Unknown;
                    };
                    let extent = match len[axis] {
                        None => None,
                        Some(Sym::Known(len)) => Some(len as u64),
                        Some(Sym::PerRow) => return Dim::Unknown,
                    };
                    let (lo, hi, _, _) = place_axis(origin, extent, n);
                    Dim::Known(hi - lo)
                })
                .collect(),
            OpShape::Crop { start, len } => input
                .iter()
                .enumerate()
                .map(|(axis, &d)| {
                    let from = start.get(axis).copied().unwrap_or(Sym::Known(0));
                    match len.get(axis).copied().flatten() {
                        Some(len) => len.dim(),
                        None => match from {
                            Sym::Known(0) => d,
                            Sym::Known(s) => d.map(|n| n.saturating_sub(s)),
                            Sym::PerRow => Dim::Unknown,
                        },
                    }
                })
                .collect(),
            OpShape::Reduce { axis: None } => vec![Dim::Known(1)],
            OpShape::Reduce { axis: Some(axis) } => {
                let mut out = input.to_vec();
                if *axis < out.len() {
                    out.remove(*axis);
                }
                if out.is_empty() {
                    out.push(Dim::Known(1));
                }
                out
            }
            // Every input is `[H, W]` or `[H, W, C]` of one H and W, so each
            // axis is the one any input knows (two that differ have no
            // output), and the channels are the inputs' counts summed.
            OpShape::JoinChannels => {
                let mut hw = match input {
                    [h, w] | [h, w, _] => [*h, *w],
                    _ => return None,
                };
                let mut channels = Some(0);
                for shape in inputs {
                    let (oh, ow, count) = match shape {
                        [h, w] => (*h, *w, Some(1)),
                        [h, w, c] => (*h, *w, c.known()),
                        _ => return None,
                    };
                    for (d, o) in hw.iter_mut().zip([oh, ow]) {
                        match (d.known(), o.known()) {
                            (Some(a), Some(b)) if a != b => return None,
                            (None, Some(_)) => *d = o,
                            _ => {}
                        }
                    }
                    channels = channels.zip(count).map(|(t, c)| t + c);
                }
                vec![hw[0], hw[1], channels.map_or(Dim::Unknown, Dim::Known)]
            }
            OpShape::InputRank => vec![Dim::Known(input.len())],
            OpShape::HwOf { of } => match (input, inputs.get(*of)) {
                ([_, _, rest @ ..], Some([h, w, ..])) => {
                    let mut dims = vec![*h, *w];
                    dims.extend_from_slice(rest);
                    dims
                }
                _ => return None,
            },
            OpShape::Canvas { of, channels } => match inputs.get(*of) {
                Some([h, w, ..]) => vec![*h, *w, Dim::Known(*channels)],
                _ => return None,
            },
            OpShape::Stack { h, w } => match input {
                [_, _] => vec![Dim::Unknown, h.dim(), w.dim()],
                [_, _, c] => vec![Dim::Unknown, h.dim(), w.dim(), *c],
                _ => return None,
            },
            // Operands of different shapes have no output: `validate` refuses
            // them, and no shape is invented for them.
            OpShape::Elementwise => match inputs {
                [a, b] => return crate::ops::binary::elementwise_dims(a, b),
                _ => input.to_vec(),
            },
            OpShape::RemoveAxis(axis) => {
                let at = resolve_axis(*axis, input.len())?;
                if input[at].known().is_some_and(|n| n != 1) {
                    return None;
                }
                let mut out = input.to_vec();
                out.remove(at);
                out
            }
            OpShape::InsertAxis(axis) => {
                let mut out = input.to_vec();
                out.insert(resolve_axis(*axis, input.len() + 1)?, Dim::Known(1));
                out
            }
        })
    }

    /// The output rank over input ranks (`None` for an input of unknown
    /// rank): the length of [`dims`](Self::dims) over symbolic inputs of those
    /// ranks, so it is not a second declaration. Over an input of unknown
    /// rank only a shape whose length ignores its input has one.
    pub fn rank(&self, inputs: &[Option<usize>]) -> Option<usize> {
        let symbolic: Option<Vec<Vec<Dim>>> = inputs
            .iter()
            .map(|rank| rank.map(|n| (0..n).map(Dim::Input).collect()))
            .collect();
        match symbolic {
            Some(shapes) => {
                let refs: Vec<&[Dim]> = shapes.iter().map(Vec::as_slice).collect();
                self.dims(&refs).map(|out| out.len())
            }
            None => match self {
                OpShape::Fixed(shape) => Some(shape.len()),
                OpShape::Transpose(perm) => Some(perm.len()),
                OpShape::Reduce { axis: None } => Some(1),
                OpShape::JoinChannels | OpShape::Canvas { .. } | OpShape::ExpandChannels(_) => {
                    Some(3)
                }
                OpShape::InputRank => Some(1),
                // Both operands have the one rank, so either tells it.
                OpShape::Elementwise => inputs.iter().flatten().next().copied(),
                OpShape::Preserve
                | OpShape::Dynamic
                | OpShape::SingleChannel
                | OpShape::ColorChannels { .. }
                | OpShape::DropChannelAxis
                | OpShape::SwapHw
                | OpShape::MaybeSwapHw
                | OpShape::RotateExpand(_)
                | OpShape::SetHw { .. }
                | OpShape::ScaleHw { .. }
                | OpShape::HeightTo(_)
                | OpShape::WidthTo(_)
                | OpShape::LongSideTo(_)
                | OpShape::ShortSideTo(_)
                | OpShape::Pad { .. }
                | OpShape::AtLeastHw { .. }
                | OpShape::Crop { .. }
                | OpShape::Blocks { .. }
                | OpShape::ClipWindow { .. }
                | OpShape::Reduce { .. }
                | OpShape::RemoveAxis(_)
                | OpShape::InsertAxis(_)
                | OpShape::HwOf { .. }
                | OpShape::Stack { .. } => None,
            },
        }
    }

    /// The highest input rank any variant's [`dims`](Self::dims) names in a
    /// pattern (`[H, W, C]`): past it every variant carries an extra axis
    /// through, drops it by position, or has no output, so evaluating up to
    /// it covers every rank. Pinned by `a_shape_is_rank_stable_past_its_patterns`.
    pub const DISTINGUISHED_RANK: usize = 3;

    /// The known output sizes over `inputs` as the plan holds them, each
    /// [`Ranked`](PlannedInput::Ranked) or of unknown rank with some leading
    /// sizes: an axis's size is known only where every rank an unranked input
    /// may have (and the shape has an output for) agrees on it. Each unranked
    /// input is evaluated over ranks `1..=max(leading.len(), DISTINGUISHED_RANK)`,
    /// which is every rank the answer can differ at. Trailing unknowns are
    /// trimmed.
    ///
    /// Positions are counted from the first axis. With one input that is
    /// sound whatever its rank for every single-input variant that reads its
    /// input from the front (`a_shape_is_rank_stable_past_its_patterns`); one
    /// that places an axis from the end (a negative `RemoveAxis` or
    /// `InsertAxis`) moves every position after it with the rank, so over an
    /// unranked input it claims nothing. With several inputs, sizes are
    /// claimed only when the output rank does not depend on the unranked
    /// inputs' ranks.
    pub fn dims_over(&self, inputs: &[PlannedInput<'_>]) -> Vec<Option<usize>> {
        let unranked = |i: &PlannedInput<'_>| matches!(i, PlannedInput::Unranked(_));
        let from_end = matches!(self, OpShape::RemoveAxis(a) | OpShape::InsertAxis(a) if *a < 0);
        if from_end && inputs.iter().any(unranked) {
            return Vec::new();
        }
        if inputs.len() > 1 && inputs.iter().any(unranked) {
            let ranks: Vec<Option<usize>> = inputs.iter().map(PlannedInput::rank).collect();
            if self.rank(&ranks).is_none() {
                return Vec::new();
            }
        }
        // Every combination of the ranks each input may have.
        let mut combos: Vec<Vec<Vec<Dim>>> = vec![Vec::new()];
        for input in inputs {
            let candidates: Vec<Vec<Dim>> = match input {
                PlannedInput::Ranked(dims) => vec![dims.to_vec()],
                PlannedInput::Unranked(leading) => {
                    (1..=leading.len().max(Self::DISTINGUISHED_RANK))
                        .map(|rank| {
                            (0..rank)
                                .map(|axis| match leading.get(axis).copied().flatten() {
                                    Some(size) => Dim::Known(size),
                                    None => Dim::Input(axis),
                                })
                                .collect()
                        })
                        .collect()
                }
            };
            combos = combos
                .into_iter()
                .flat_map(|combo| {
                    candidates.iter().map(move |c| {
                        let mut combo = combo.clone();
                        combo.push(c.clone());
                        combo
                    })
                })
                .collect();
        }
        let outs: Vec<Vec<Dim>> = combos
            .iter()
            .filter_map(|combo| {
                let refs: Vec<&[Dim]> = combo.iter().map(Vec::as_slice).collect();
                self.dims(&refs)
            })
            .collect();
        let width = outs.iter().map(Vec::len).max().unwrap_or(0);
        let mut sizes: Vec<Option<usize>> = (0..width)
            .map(|axis| {
                let mut claims = outs.iter().filter_map(|out| out.get(axis).copied());
                let first = claims.next()?.known()?;
                claims.all(|d| d.known() == Some(first)).then_some(first)
            })
            .collect();
        while sizes.last() == Some(&None) {
            sizes.pop();
        }
        sizes
    }

    /// The output shape for known input shapes: [`dims`](Self::dims) on known
    /// sizes, which yields known sizes. `None` when not knowable before
    /// execution (a data-dependent length): distinct from `Some(vec![])`, the
    /// rank-0 shape, so a caller cannot take "unknown" for "scalar".
    pub fn concrete(&self, inputs: &[&[usize]]) -> Option<Vec<usize>> {
        let known: Vec<Vec<Dim>> = inputs
            .iter()
            .map(|s| s.iter().map(|&n| Dim::Known(n)).collect())
            .collect();
        let refs: Vec<&[Dim]> = known.iter().map(Vec::as_slice).collect();
        self.dims(&refs).map(|dims| {
            dims.into_iter()
                .map(|d| {
                    d.known()
                        .expect("an op's shape over known sizes and known parameters is known")
                })
                .collect()
        })
    }

    /// Whether the op provably hands every element through where it was —
    /// the output is the input's shape *and* nothing was offset — over
    /// `input`, or over any input at all when the rank is unknown (`None`).
    ///
    /// A crop away from a known-zero origin never preserves: it can keep the
    /// input's shape only by running past the edge. Any per-row parameter
    /// ([`Sym::PerRow`]) leaves its axis unknown, so it never proves anything.
    pub fn preserves(&self, input: Option<&[Dim]>) -> bool {
        let zero = |s: &Sym<usize>| *s == Sym::Known(0);
        let for_any_input = match self {
            OpShape::Preserve => true,
            OpShape::Pad {
                top,
                bottom,
                left,
                right,
            } => [top, bottom, left, right].into_iter().all(zero),
            OpShape::Crop { start, len } => {
                if !start.iter().all(zero) {
                    return false;
                }
                len.iter().all(Option::is_none)
            }
            OpShape::Fixed(_)
            | OpShape::Dynamic
            | OpShape::SingleChannel
            | OpShape::ColorChannels { .. }
            | OpShape::DropChannelAxis
            | OpShape::ExpandChannels(_)
            | OpShape::SwapHw
            | OpShape::MaybeSwapHw
            | OpShape::RotateExpand(_)
            | OpShape::SetHw { .. }
            | OpShape::ScaleHw { .. }
            | OpShape::HeightTo(_)
            | OpShape::WidthTo(_)
            | OpShape::LongSideTo(_)
            | OpShape::ShortSideTo(_)
            | OpShape::AtLeastHw { .. }
            | OpShape::Transpose(_)
            | OpShape::Blocks { .. }
            | OpShape::ClipWindow { .. }
            | OpShape::Reduce { .. }
            | OpShape::Elementwise
            | OpShape::RemoveAxis(_)
            | OpShape::InsertAxis(_)
            | OpShape::JoinChannels
            | OpShape::InputRank
            | OpShape::Canvas { .. }
            | OpShape::HwOf { .. }
            | OpShape::Stack { .. } => false,
        };
        for_any_input || input.is_some_and(|input| self.dims(&[input]).as_deref() == Some(input))
    }
}

#[cfg(test)]
mod derived_size_tests {
    //! A size derived by keeping an aspect ratio is `round(n * t / d)`
    //! computed exactly, a tie rounding up, and never below one pixel.

    use super::{OpShape, Sym};

    fn hw(shape: OpShape, h: usize, w: usize) -> (usize, usize) {
        let out = shape.concrete(&[&[h, w, 1]]).unwrap();
        (out[0], out[1])
    }

    /// 21 * 31 / 14 = 46.5 exactly: it rounds up, like 7.5 and 1.5 do. The
    /// f32 ratio made it 46.499996 and rounded it down.
    #[test]
    fn an_exact_tie_rounds_up() {
        assert_eq!(hw(OpShape::HeightTo(Sym::Known(21)), 14, 31), (21, 47));
        assert_eq!(hw(OpShape::WidthTo(Sym::Known(21)), 31, 14), (47, 21));
        assert_eq!(hw(OpShape::HeightTo(Sym::Known(3)), 2, 5), (3, 8)); // 7.5
        assert_eq!(hw(OpShape::LongSideTo(Sym::Known(21)), 14, 31), (9, 21)); // 9.48
        assert_eq!(hw(OpShape::ShortSideTo(Sym::Known(21)), 14, 31), (21, 47));
        let scale = OpShape::ScaleHw {
            sy: Sym::Known(0.5),
            sx: Sym::Known(0.5),
        };
        assert_eq!(hw(scale, 3, 5), (2, 3)); // 1.5, 2.5
    }

    /// No derived size is zero: resize_max(1) of 3x1, resize_scale(0.25) of
    /// 1x1 and letterbox's fit of 1x3 into 1x1 used to give an empty axis.
    #[test]
    fn a_derived_size_is_at_least_one_pixel() {
        assert_eq!(hw(OpShape::LongSideTo(Sym::Known(1)), 3, 1), (1, 1));
        let scale = OpShape::ScaleHw {
            sy: Sym::Known(0.25),
            sx: Sym::Known(0.25),
        };
        assert_eq!(hw(scale, 1, 1), (1, 1));
        assert_eq!(hw(OpShape::HeightTo(Sym::Known(1)), 100, 2), (1, 1));
        assert_eq!(crate::ops::image::letterbox_fit(1, 3, 1, 1), (1, 1));
        assert_eq!(crate::ops::image::letterbox_fit(14, 31, 21, 100), (21, 47));
    }
}

#[cfg(test)]
mod symbolic_tests {
    //! `OpShape::dims` over symbolic sizes: what the planner reads instead of
    //! probing the op with placeholder values.

    use super::{Dim, OpShape, PlannedInput, Sym};
    use Dim::{Input, Known, Unknown};

    fn dims(shape: OpShape, input: &[Dim]) -> Vec<Dim> {
        shape.dims(&[input]).expect("inferable")
    }

    const IMAGE: [Dim; 3] = [Input(0), Input(1), Known(3)];

    #[test]
    fn a_per_row_parameter_leaves_only_its_own_axis_unknown() {
        let resize = |h| OpShape::SetHw {
            h,
            w: Sym::Known(100),
        };
        assert_eq!(
            dims(resize(Sym::Known(224)), &IMAGE),
            [Known(224), Known(100), Known(3)]
        );
        assert_eq!(
            dims(resize(Sym::PerRow), &IMAGE),
            [Unknown, Known(100), Known(3)]
        );
        // An aspect-ratio resize over an unknown input knows only its target.
        assert_eq!(
            dims(OpShape::HeightTo(Sym::Known(8)), &IMAGE),
            [Known(8), Unknown, Known(3)]
        );
    }

    #[test]
    fn an_unknown_input_axis_is_carried_as_itself() {
        assert_eq!(dims(OpShape::Preserve, &IMAGE), IMAGE);
        assert_eq!(
            dims(OpShape::SwapHw, &IMAGE),
            [Input(1), Input(0), Known(3)]
        );
        assert_eq!(
            dims(OpShape::Transpose(vec![2, 0, 1]), &IMAGE),
            [Known(3), Input(0), Input(1)]
        );
        let zero = Sym::Known(0);
        let pad = |top| OpShape::Pad {
            top,
            bottom: zero,
            left: zero,
            right: zero,
        };
        // A zero pad provably preserves an unknown shape; a real one does not.
        assert_eq!(dims(pad(zero), &IMAGE), IMAGE);
        assert!(pad(zero).preserves(None));
        assert_eq!(dims(pad(Sym::Known(2)), &IMAGE)[0], Unknown);
        assert_eq!(
            dims(pad(Sym::Known(2)), &[Known(10), Known(10)]),
            [Known(12), Known(10)]
        );
        assert!(!pad(Sym::PerRow).preserves(Some(&IMAGE)));
    }

    #[test]
    fn a_crop_to_the_end_from_the_origin_is_the_input() {
        let crop = |top, height| OpShape::Crop {
            start: vec![top, Sym::Known(0)],
            len: vec![height, None],
        };
        assert_eq!(dims(crop(Sym::Known(0), None), &IMAGE), IMAGE);
        assert!(crop(Sym::Known(0), None).preserves(None));
        // A full-extent window at a known-zero origin preserves a known shape;
        // at any other origin it would run past the edge, so never.
        let full = [Known(4), Known(6)];
        assert!(crop(Sym::Known(0), Some(Sym::Known(4))).preserves(Some(&full)));
        assert!(!crop(Sym::Known(2), Some(Sym::Known(4))).preserves(Some(&full)));
        assert!(!crop(Sym::PerRow, Some(Sym::Known(4))).preserves(Some(&full)));
        assert_eq!(
            dims(crop(Sym::Known(2), None), &[Known(10), Known(6)]),
            [Known(8), Known(6)]
        );
        assert_eq!(dims(crop(Sym::PerRow, None), &IMAGE)[0], Unknown);
        assert_eq!(
            dims(crop(Sym::PerRow, Some(Sym::Known(4))), &IMAGE)[0],
            Known(4)
        );
    }

    #[test]
    fn a_per_row_rotation_is_known_only_for_a_square() {
        assert_eq!(
            dims(OpShape::MaybeSwapHw, &[Known(5), Known(5), Known(3)]),
            [Known(5), Known(5), Known(3)]
        );
        assert_eq!(
            dims(OpShape::MaybeSwapHw, &[Known(5), Known(4), Known(3)]),
            [Unknown, Unknown, Known(3)]
        );
        assert_eq!(
            dims(OpShape::RotateExpand(Sym::PerRow), &[Known(5), Known(4)]),
            [Unknown, Unknown]
        );
        assert_eq!(
            dims(
                OpShape::RotateExpand(Sym::Known(90.0)),
                &[Known(5), Known(4)]
            ),
            [Known(4), Known(5)]
        );
    }

    #[test]
    fn a_data_dependent_shape_is_not_inferable() {
        assert_eq!(OpShape::Dynamic.dims(&[&IMAGE]), None);
        // Unknown is `None`, never the rank-0 `Some(vec![])`.
        assert_eq!(OpShape::Dynamic.concrete(&[&[4, 4]]), None);
    }

    #[test]
    fn the_rank_is_the_length_of_the_shape() {
        let k = |n| Sym::Known(n);
        let cases: Vec<(OpShape, Option<usize>, Option<usize>)> = vec![
            (OpShape::Preserve, Some(3), Some(3)),
            (OpShape::SingleChannel, Some(3), Some(3)),
            (OpShape::DropChannelAxis, Some(3), Some(2)),
            (
                OpShape::ColorChannels {
                    channels: 3,
                    to_gray: false,
                },
                Some(2),
                Some(3),
            ),
            (OpShape::Reduce { axis: Some(0) }, Some(3), Some(2)),
            (OpShape::Reduce { axis: Some(0) }, Some(1), Some(1)),
            (OpShape::Reduce { axis: None }, Some(3), Some(1)),
            (OpShape::Fixed(vec![k(4), k(2)]), Some(3), Some(2)),
            (OpShape::Transpose(vec![1, 0, 2]), Some(3), Some(3)),
            (OpShape::JoinChannels, Some(2), Some(3)),
            (OpShape::InputRank, Some(3), Some(1)),
            (OpShape::Dynamic, Some(3), None),
            // An unknown input rank leaves every input-following shape unknown.
            (OpShape::Preserve, None, None),
            (OpShape::Reduce { axis: Some(0) }, None, None),
        ];
        for (shape, input, expected) in cases {
            assert_eq!(shape.rank(&[input]), expected, "{shape:?} over {input:?}");
        }
    }

    /// One sample of every variant (the match makes a new variant a compile
    /// error here until it has one).
    fn every_variant() -> Vec<OpShape> {
        let k = |n| Sym::Known(n);
        let samples = vec![
            OpShape::Preserve,
            OpShape::Fixed(vec![k(4), Sym::PerRow]),
            OpShape::Dynamic,
            OpShape::SingleChannel,
            OpShape::ColorChannels {
                channels: 3,
                to_gray: false,
            },
            OpShape::ColorChannels {
                channels: 1,
                to_gray: true,
            },
            OpShape::DropChannelAxis,
            OpShape::SwapHw,
            OpShape::MaybeSwapHw,
            OpShape::RotateExpand(Sym::Known(30.0)),
            OpShape::SetHw { h: k(5), w: k(6) },
            OpShape::ScaleHw {
                sy: Sym::Known(2.0),
                sx: Sym::Known(0.5),
            },
            OpShape::HeightTo(k(8)),
            OpShape::WidthTo(k(8)),
            OpShape::LongSideTo(k(8)),
            OpShape::ShortSideTo(k(8)),
            OpShape::Pad {
                top: k(1),
                bottom: k(2),
                left: k(3),
                right: k(0),
            },
            OpShape::AtLeastHw { h: k(9), w: k(9) },
            OpShape::Transpose(vec![1, 0, 2]),
            OpShape::Crop {
                start: vec![k(1), k(0)],
                len: vec![Some(k(2)), None],
            },
            OpShape::ClipWindow {
                start: [Sym::Known(-1), Sym::Known(2)],
                len: [Some(k(3)), None],
            },
            OpShape::Blocks { h: k(2), w: k(3) },
            OpShape::HwOf { of: 1 },
            OpShape::Reduce { axis: None },
            OpShape::Reduce { axis: Some(0) },
            OpShape::Reduce { axis: Some(3) },
            OpShape::Elementwise,
            OpShape::RemoveAxis(-1),
            OpShape::RemoveAxis(0),
            OpShape::InsertAxis(-1),
            OpShape::InsertAxis(1),
            OpShape::JoinChannels,
            OpShape::InputRank,
            OpShape::Canvas { of: 1, channels: 1 },
            OpShape::Canvas { of: 0, channels: 2 },
            OpShape::ExpandChannels(3),
            OpShape::Stack { h: k(4), w: k(5) },
            OpShape::Stack {
                h: Sym::PerRow,
                w: k(5),
            },
        ];
        for shape in &samples {
            match shape {
                OpShape::Preserve
                | OpShape::Fixed(_)
                | OpShape::Dynamic
                | OpShape::SingleChannel
                | OpShape::ColorChannels { .. }
                | OpShape::DropChannelAxis
                | OpShape::SwapHw
                | OpShape::MaybeSwapHw
                | OpShape::RotateExpand(_)
                | OpShape::SetHw { .. }
                | OpShape::ScaleHw { .. }
                | OpShape::HeightTo(_)
                | OpShape::WidthTo(_)
                | OpShape::LongSideTo(_)
                | OpShape::ShortSideTo(_)
                | OpShape::Pad { .. }
                | OpShape::AtLeastHw { .. }
                | OpShape::Transpose(_)
                | OpShape::Crop { .. }
                | OpShape::ClipWindow { .. }
                | OpShape::Blocks { .. }
                | OpShape::HwOf { .. }
                | OpShape::Reduce { .. }
                | OpShape::Elementwise
                | OpShape::RemoveAxis(_)
                | OpShape::InsertAxis(_)
                | OpShape::JoinChannels
                | OpShape::InputRank
                | OpShape::Canvas { .. }
                | OpShape::ExpandChannels(_)
                | OpShape::Stack { .. } => {}
            }
        }
        samples
    }

    /// `dims_over` evaluates ranks only up to
    /// `DISTINGUISHED_RANK` (or the leading sizes' length); that is sound only
    /// if no variant tells a higher rank apart. Every size it claims must hold
    /// at every higher rank too, or the axis be absent there.
    /// `dims` is total over empty axes too: every variant, over inputs with a
    /// zero height and/or width. A size derived by keeping the aspect ratio
    /// divides by an input side, which panicked on a zero one; resampling an
    /// empty image has no output (the resize contracts refuse it).
    #[test]
    fn dims_is_total_over_empty_axes() {
        let inputs: [&[Dim]; 5] = [
            &[Known(0), Known(4), Known(1)],
            &[Known(4), Known(0), Known(1)],
            &[Known(0), Known(0)],
            &[Known(0), Input(1), Known(3)],
            &[Known(0)],
        ];
        for shape in every_variant() {
            for input in inputs {
                let out = std::panic::catch_unwind(|| shape.dims(&[input]));
                assert!(out.is_ok(), "{shape:?} over {input:?} panicked");
            }
        }
        for shape in [
            OpShape::HeightTo(Sym::Known(10)),
            OpShape::WidthTo(Sym::Known(10)),
            OpShape::LongSideTo(Sym::Known(10)),
            OpShape::ShortSideTo(Sym::Known(10)),
        ] {
            assert_eq!(
                shape.dims(&[&[Known(0), Known(4), Known(1)]]),
                None,
                "{shape:?}"
            );
            assert_eq!(
                shape.dims(&[&[Known(4), Known(0), Known(1)]]),
                None,
                "{shape:?}"
            );
        }
    }

    #[test]
    fn a_shape_is_rank_stable_past_its_patterns() {
        for leading in [vec![], vec![Some(7)], vec![Some(7), Some(9), Some(3)]] {
            let top = leading.len().max(OpShape::DISTINGUISHED_RANK);
            for shape in every_variant() {
                let claimed = shape.dims_over(&[PlannedInput::Unranked(&leading)]);
                for rank in top + 1..=top + 3 {
                    let input: Vec<Dim> = (0..rank)
                        .map(|axis| match leading.get(axis).copied().flatten() {
                            Some(size) => Known(size),
                            None => Input(axis),
                        })
                        .collect();
                    // No output at this rank: no claim can be false there.
                    let Some(out) = shape.dims(&[&input]) else {
                        continue;
                    };
                    for (axis, size) in claimed.iter().enumerate() {
                        let Some(size) = size else { continue };
                        assert!(
                            out.get(axis).is_none_or(|d| d.known() == Some(*size)),
                            "{shape:?} (leading {leading:?}): claims axis {axis} is {size}, \
                             but over rank {rank} it is {:?}",
                            out.get(axis)
                        );
                    }
                }
            }
        }
    }

    /// With several inputs, sizes claimed over an operand of unknown rank
    /// must hold at every rank it may have: for every two-input variant, over
    /// ranked first inputs and an unranked operand, every size `dims_over`
    /// claims is the size at operand ranks past the evaluated ones too.
    #[test]
    fn an_unranked_operand_claims_only_what_every_rank_keeps() {
        use PlannedInput::{Ranked, Unranked};
        let two_input = [
            OpShape::Elementwise,
            OpShape::JoinChannels,
            OpShape::Canvas { of: 1, channels: 1 },
        ];
        let firsts: [&[Dim]; 3] = [
            &[Known(8), Known(9)],
            &[Known(8), Known(9), Known(3)],
            &[Known(8), Known(9), Known(7), Known(3)],
        ];
        for shape in &two_input {
            for first in firsts {
                for leading in [vec![], vec![Some(4)], vec![Some(4), Some(5)]] {
                    let claimed = shape.dims_over(&[Ranked(first), Unranked(&leading)]);
                    let top = leading.len().max(OpShape::DISTINGUISHED_RANK);
                    for rank in top + 1..=top + 3 {
                        let operand: Vec<Dim> = (0..rank)
                            .map(|axis| {
                                leading
                                    .get(axis)
                                    .copied()
                                    .flatten()
                                    .map_or(Input(axis), Known)
                            })
                            .collect();
                        let Some(out) = shape.dims(&[first, &operand]) else {
                            continue;
                        };
                        for (axis, size) in claimed.iter().enumerate() {
                            let Some(size) = size else { continue };
                            assert!(
                                out.get(axis).is_some_and(|d| d.known() == Some(*size)),
                                "{shape:?} over {first:?} and an operand of rank {rank} \
                                 (leading {leading:?}): claims axis {axis} is {size}, but \
                                 it is {:?}",
                                out.get(axis)
                            );
                        }
                    }
                }
            }
        }
        // A canvas of unknown rank still gives the H and W it declares.
        assert_eq!(
            OpShape::Canvas { of: 1, channels: 1 }
                .dims_over(&[Ranked(&[]), Unranked(&[Some(4), Some(5)])]),
            [Some(4), Some(5), Some(1)]
        );
    }

    #[test]
    fn an_unknown_rank_knows_only_what_every_rank_agrees_on() {
        // A resize's shape sets H and W from rank 2 up and leaves a rank-1
        // input as it is, so only W (which a rank-1 input lacks) is known. A
        // grayscale has an output only at ranks 2 and 3, and keeps a known H.
        assert_eq!(
            OpShape::SetHw {
                h: Sym::Known(4),
                w: Sym::Known(5)
            }
            .dims_over(&[PlannedInput::Unranked(&[])]),
            [None, Some(5)]
        );
        assert_eq!(
            OpShape::SingleChannel.dims_over(&[PlannedInput::Unranked(&[Some(8)])]),
            [Some(8), None, Some(1)]
        );
        // A declared size past the three the keywords name is carried too.
        assert_eq!(
            OpShape::Preserve.dims_over(&[PlannedInput::Unranked(&[
                None,
                None,
                None,
                None,
                Some(6)
            ])]),
            [None, None, None, None, Some(6)]
        );
    }

    /// The shapes `rank` answers for over an unknown input rank really do
    /// ignore the input: the same length over every rank that has an output.
    #[test]
    fn a_rank_known_without_the_input_holds_over_every_input() {
        let shapes = [
            OpShape::Fixed(vec![Sym::Known(4), Sym::PerRow]),
            OpShape::Transpose(vec![2, 0, 1]),
            OpShape::Reduce { axis: None },
            OpShape::JoinChannels,
            OpShape::InputRank,
            OpShape::Canvas { of: 1, channels: 1 },
        ];
        for shape in shapes {
            let claimed = shape.rank(&[None]).expect("answers without the input");
            for n in 1..=4 {
                let at = shape.rank(&[Some(n)]);
                assert!(
                    at.is_none_or(|at| at == claimed),
                    "{shape:?} over rank {n}: {at:?}"
                );
            }
        }
    }
}

#[cfg(test)]
mod window_tests {
    //! `place_axis`: a window past the edge, at any `i64` origin.

    use super::place_axis;

    #[test]
    fn a_window_inside_and_past_the_edge() {
        assert_eq!(place_axis(2, Some(3), 10), (2, 5, 0, 0));
        assert_eq!(place_axis(-2, Some(5), 10), (0, 3, 2, 0));
        assert_eq!(place_axis(8, Some(5), 10), (8, 10, 0, 3));
        assert_eq!(place_axis(12, Some(2), 10), (10, 10, 0, 2));
    }

    /// An origin at either end of `i64` overflowed `-origin` and
    /// `end - origin`: a panic in a debug build, a wrapped window in release.
    #[test]
    fn an_extreme_origin_is_a_window_wholly_outside() {
        assert_eq!(place_axis(i64::MIN, Some(4), 10), (0, 0, 4, 0));
        assert_eq!(place_axis(i64::MAX, Some(4), 10), (10, 10, 0, 4));
        let (lo, hi, before, after) = place_axis(i64::MIN, None, 10);
        assert_eq!((lo, hi, after), (0, 10, 0));
        assert_eq!(before, 1 << 63);
        assert_eq!(place_axis(i64::MAX, None, 10), (10, 10, 0, 0));
    }
}
