//! Morphology: erode, dilate and the gradient, over a square or a disk.
//!
//! Every channel is filtered on its own, alpha included. A row is read as its
//! pixels' interleaved elements, where a step of one pixel is `channels`
//! elements, so an image of any channel count runs the same loops.
//!
//! The cost per pixel does not grow with the square's side. Its two passes are
//! separate: along a row, each step folds three copies of the windows so far,
//! which triples their width ([`row_windows`]); down the columns, the running
//! folds of van Herk (1992) and Gil and Werman (1993) take three folds per
//! element whatever the height ([`SquareExtreme`]). A disk is not separable
//! and costs its radius ([`DiskExtreme`]).

use crate::core::buffer::ViewBuffer;
use crate::core::dispatch::{dispatch, SimdKernel};
use crate::core::dtype::{with_dtype, ViewType};
use crate::ops::Footprint;

/// Erosion: each channel's minimum over the footprint, edges replicated.
pub(crate) fn apply_erode(
    buf: ViewBuffer,
    ksize: u32,
    iterations: u32,
    footprint: Footprint,
) -> ViewBuffer {
    morph_iterated::<true>(buf, ksize, iterations, footprint)
}

/// Dilation: each channel's maximum over the footprint, edges replicated.
pub(crate) fn apply_dilate(
    buf: ViewBuffer,
    ksize: u32,
    iterations: u32,
    footprint: Footprint,
) -> ViewBuffer {
    morph_iterated::<false>(buf, ksize, iterations, footprint)
}

/// `iterations` min (or max) passes of a `ksize` window.
///
/// For a square, **one** pass of radius `iterations * (ksize / 2)`. Growing a
/// window by radius `r` and then by `r` again reaches every pixel within `2r`
/// and nothing further, and the min of mins is the min over the union. That
/// holds at the border too — replicating the edge clamps each step's index,
/// and a clamp of a clamped interval is the clamp of the wider interval — and
/// for the separable passes, since row and column minima commute.
///
/// Where the fold's order shows ([`order_shows`]) the passes stay: which NaN
/// or which signed zero survives depends on their structure, and one wide pass
/// differs (`tests/it/morph_ref.rs`, NaN and signed-zero cases).
///
/// A disk keeps the passes always: two discrete disks do not compose into one
/// larger disk (the radius-2 disk twice reaches `(4, 0)`, `(3, 1)` and
/// `(2, 2)` but not the radius-4 disk's `(3, 2)`), so `iterations` means that
/// many disk passes.
fn morph_iterated<const MIN: bool>(
    buf: ViewBuffer,
    ksize: u32,
    iterations: u32,
    footprint: Footprint,
) -> ViewBuffer {
    let radius = (ksize / 2) as usize;
    if radius == 0 || iterations == 0 {
        return buf;
    }
    let buf = buf.to_dense_rows();
    with_dtype!(buf.dtype(), T => {
        let ordered = order_shows::<T>(&buf);
        let (passes, radius) = match footprint {
            Footprint::Square if !ordered => (1, radius * iterations as usize),
            Footprint::Square | Footprint::Disk => (iterations, radius),
        };
        (0..passes).fold(buf, |buf, _| {
            let shape = crate::core::layout::Dims::from_slice(buf.shape());
            let out = extreme::<T, MIN>(&buf, radius, footprint, ordered);
            ViewBuffer::from_vec_with_shape(out, shape)
        })
    })
}

/// Morphological gradient: dilate(input) − erode(input), clamped to the
/// dtype's range. Output dtype matches input.
pub(crate) fn apply_morph_gradient(
    buf: ViewBuffer,
    ksize: u32,
    footprint: Footprint,
) -> ViewBuffer {
    let radius = (ksize / 2) as usize;
    let buf = buf.to_dense_rows();
    let shape = crate::core::layout::Dims::from_slice(buf.shape());
    with_dtype!(buf.dtype(), T => {
        let ordered = order_shows::<T>(&buf);
        let mut out = extreme::<T, false>(&buf, radius, footprint, ordered);
        let eroded = extreme::<T, true>(&buf, radius, footprint, ordered);
        for (d, &e) in out.iter_mut().zip(&eroded) {
            *d = d.sub_floor_zero(e);
        }
        ViewBuffer::from_vec_with_shape(out, shape)
    })
}

/// What the kernels ask of an element beyond its order.
trait MorphElement: ViewType + Default + PartialOrd {
    /// Whether the order a fold meets this value in can show in its result: a
    /// NaN (the first met is kept, payload and all), or a `-0.0`, which
    /// equals `0.0` in other bits.
    fn order_shows(self) -> bool;

    /// `max(self - other, 0)`, saturating at the dtype's maximum, in the dtype
    /// itself: the gradient's dilate − erode (never negative, but an i8
    /// 127 − (−128) exceeds i8).
    fn sub_floor_zero(self, other: Self) -> Self;
}

macro_rules! morph_int {
    ($($t:ty),+) => {$(
        impl MorphElement for $t {
            #[inline(always)]
            fn order_shows(self) -> bool {
                false
            }
            #[inline(always)]
            fn sub_floor_zero(self, other: Self) -> Self {
                self.saturating_sub(other).max(0)
            }
        }
    )+};
}
morph_int!(u8, i8, u16, i16, u32, i32, u64, i64);

macro_rules! morph_float {
    ($($t:ty),+) => {$(
        impl MorphElement for $t {
            #[inline(always)]
            fn order_shows(self) -> bool {
                self.is_nan() | (self.to_bits() == <$t>::to_bits(-0.0))
            }
            #[inline(always)]
            fn sub_floor_zero(self, other: Self) -> Self {
                // NaN stays NaN (`f32::max` would make it 0).
                crate::ops::util::maximum(self - other, 0.0)
            }
        }
    )+};
}
morph_float!(f32, f64);

/// The rows of a morphology op's input, read in place at the view's own row
/// stride (a crop, a vertical flip).
fn packed_rows<T: ViewType>(buf: &ViewBuffer) -> Vec<&[T]> {
    buf.dense_rows::<T>()
        .expect("a rank-2 or rank-3 buffer has packed rows after to_dense_rows")
}

/// Whether any value of `buf` makes the order of a fold show in its result
/// ([`MorphElement::order_shows`]). Without one, equal values are equal bits,
/// so a min or max may be folded in any order and grouping, by the one
/// comparison [`pick`] then takes.
fn order_shows<T: MorphElement>(buf: &ViewBuffer) -> bool {
    packed_rows::<T>(buf)
        .iter()
        .any(|row| row.iter().fold(false, |seen, x| seen | x.order_shows()))
}

/// One min (or max) pass of radius `radius` over each channel.
fn extreme<T: MorphElement, const MIN: bool>(
    buf: &ViewBuffer,
    radius: usize,
    footprint: Footprint,
    ordered: bool,
) -> Vec<T> {
    let rows = packed_rows::<T>(buf);
    if rows.first().is_none_or(|row| row.is_empty()) {
        return Vec::new();
    }
    let rows = &rows[..];
    let channels = buf.shape().get(2).copied().unwrap_or(1);
    match (footprint, ordered) {
        (Footprint::Square, false) => dispatch(SquareExtreme::<T, MIN, false> {
            rows,
            channels,
            radius,
        }),
        (Footprint::Square, true) => dispatch(SquareExtreme::<T, MIN, true> {
            rows,
            channels,
            radius,
        }),
        (Footprint::Disk, false) => dispatch(DiskExtreme::<T, MIN, false> {
            rows,
            channels,
            radius,
        }),
        (Footprint::Disk, true) => dispatch(DiskExtreme::<T, MIN, true> {
            rows,
            channels,
            radius,
        }),
    }
}

/// The extreme of two folds, `first` the one earlier in the window's order.
///
/// `ORDERED` is [`crate::ops::util`]'s rule: a NaN is the result wherever it
/// sits, the first met kept, and a tie keeps `first`. It is associative, and
/// folding a value twice changes nothing after its first time, so a fold may
/// be regrouped, and overlapping runs folded together, as long as the runs
/// stay in order. Otherwise ([`order_shows`]) one comparison gives the same
/// bits for a third of the instructions, in any order.
#[inline(always)]
fn pick<T: PartialOrd + Copy, const MIN: bool, const ORDERED: bool>(first: T, second: T) -> T {
    match (ORDERED, MIN) {
        (true, true) => crate::ops::util::minimum(first, second),
        (true, false) => crate::ops::util::maximum(first, second),
        (false, true) if second < first => second,
        (false, false) if second > first => second,
        (false, _) => first,
    }
}

/// `dst = pick(first, second)`, element by element.
#[inline(always)]
fn fold_rows<T: MorphElement, const MIN: bool, const ORDERED: bool>(
    dst: &mut [T],
    first: &[T],
    second: &[T],
) {
    for ((dst, &a), &b) in dst.iter_mut().zip(first).zip(second) {
        *dst = pick::<T, MIN, ORDERED>(a, b);
    }
}

/// Fill `pad` with `row` in its middle and `row`'s edge pixels repeated from
/// there to both of its ends.
#[inline(always)]
fn replicate_edges<T: Copy>(row: &[T], channels: usize, pad: &mut [T]) {
    let side = (pad.len() - row.len()) / 2;
    let (left, rest) = pad.split_at_mut(side);
    let (middle, right) = rest.split_at_mut(row.len());
    middle.copy_from_slice(row);
    for pixel in left.chunks_exact_mut(channels) {
        pixel.copy_from_slice(&row[..channels]);
    }
    for pixel in right.chunks_exact_mut(channels) {
        pixel.copy_from_slice(&row[row.len() - channels..]);
    }
}

/// The row pass: `dst[x]` is the extreme of `row` over `x ± radius` pixels of
/// its channel, edges replicated.
///
/// The windows widen in place of being scanned: folding the windows of width
/// `m` that start 0, `m` and `2m` pixels on gives width `3m`, and the last
/// step overlaps them to end at `2 * radius + 1` exactly. So a window of 3 is
/// one pass of two comparisons, of 9 two and of 27 three, each a loop over
/// whole rows (doubling them instead took 15% longer up to a width of 9, and
/// as long from there).
#[inline(always)]
fn row_windows<T: MorphElement, const MIN: bool, const ORDERED: bool>(
    row: &[T],
    channels: usize,
    radius: usize,
    [windows, wider]: &mut [Vec<T>; 2],
    dst: &mut [T],
) {
    let full = 2 * radius + 1;
    replicate_edges(row, channels, windows);
    let mut width = 1;
    let mut len = windows.len();
    while width < full {
        // The last of the three windows starts this many pixels on.
        let reach = (2 * width).min(full - width);
        width += reach;
        len -= reach * channels;
        let to = if width == full {
            &mut *dst
        } else {
            &mut wider[..len]
        };
        let second = &windows[reach.div_ceil(2) * channels..][..len];
        let third = &windows[reach * channels..][..len];
        for (((to, &a), &b), &c) in to.iter_mut().zip(&windows[..len]).zip(second).zip(third) {
            *to = pick::<T, MIN, ORDERED>(pick::<T, MIN, ORDERED>(a, b), c);
        }
        std::mem::swap(windows, wider);
    }
    if radius == 0 {
        dst.copy_from_slice(row);
    }
    if ORDERED {
        // The fold starts at the centre, then takes the window in order.
        for (dst, &centre) in dst.iter_mut().zip(row) {
            *dst = pick::<T, MIN, ORDERED>(centre, *dst);
        }
    }
}

/// One min (or max) pass over the square of radius `radius`, edges
/// replicated: the row pass, then the same extreme down each column.
///
/// The columns take van Herk's three folds per element. The rows, with the
/// edge rows repeated `radius` times past the image, are cut into blocks of
/// the window's height `n`; a window of `n` rows ending at row `p` of a block
/// is the tail of the block before from its row `p + 1` and the head of this
/// one up to `p`, each a running fold over its block. Only two blocks of rows
/// are held, whatever the image's height.
///
/// Both passes fold in window order from the centre (`tests/it/morph_ref.rs`
/// pins which NaN and which signed zero survives).
#[derive(Clone, Copy)]
struct SquareExtreme<'a, T, const MIN: bool, const ORDERED: bool> {
    rows: &'a [&'a [T]],
    channels: usize,
    radius: usize,
}

impl<T: MorphElement, const MIN: bool, const ORDERED: bool> SimdKernel
    for SquareExtreme<'_, T, MIN, ORDERED>
{
    type Output = Vec<T>;

    #[inline(always)]
    fn run(self) -> Vec<T> {
        let Self {
            rows,
            channels,
            radius,
        } = self;
        let (h, len) = (rows.len(), rows[0].len());
        // Further out than the far edge, a window only meets the edge again.
        let (rx, ry) = (radius.min(len / channels - 1), radius.min(h - 1));
        let n = 2 * ry + 1;
        let at = |p: usize| p * len..(p + 1) * len;

        let mut scratch = [(); 2].map(|()| vec![T::default(); len + 2 * rx * channels]);
        let mut block = vec![T::default(); n * len];
        let mut tails = vec![T::default(); n * len];
        let mut head = vec![T::default(); len];
        let mut out = vec![T::default(); h * len];
        for j in 0..h + 2 * ry {
            let p = j % n;
            if j == 0 || (ry + 1..ry + h).contains(&j) {
                let row = rows[j.saturating_sub(ry)];
                row_windows::<T, MIN, ORDERED>(row, channels, rx, &mut scratch, &mut block[at(p)]);
            } else {
                block.copy_within(at((p + n - 1) % n), p * len);
            }
            // A fold of one row is that row, read where it lies.
            match p {
                0 => {}
                1 => fold_rows::<T, MIN, ORDERED>(&mut head, &block[at(0)], &block[at(1)]),
                _ => {
                    for (head, &x) in head.iter_mut().zip(&block[at(p)]) {
                        *head = pick::<T, MIN, ORDERED>(*head, x);
                    }
                }
            }
            if let Some(y) = j.checked_sub(2 * ry) {
                let dst = &mut out[at(y)];
                let head = if p == 0 { &block[at(0)] } else { &head[..] };
                if p + 1 == n {
                    dst.copy_from_slice(head);
                } else {
                    let tail = if p + 2 == n { &block } else { &tails };
                    fold_rows::<T, MIN, ORDERED>(dst, &tail[at(p + 1)], head);
                }
                if ORDERED {
                    for (dst, &centre) in dst.iter_mut().zip(&block[at((j - ry) % n)]) {
                        *dst = pick::<T, MIN, ORDERED>(centre, *dst);
                    }
                }
            }
            if p + 1 == n {
                for q in (1..p).rev() {
                    let (tail, later) = tails.split_at_mut((q + 1) * len);
                    let later = if q + 1 == p {
                        &block[at(p)]
                    } else {
                        &later[..len]
                    };
                    fold_rows::<T, MIN, ORDERED>(&mut tail[at(q)], &block[at(q)], later);
                }
            }
        }
        out
    }
}

/// One min (or max) pass over the disk of radius `radius`: the pixels within
/// Euclidean distance `radius` of the centre, edges replicated.
///
/// The disk is a stack of row spans, `dy` rows from the centre reaching
/// `half(dy) = floor(sqrt(radius² − dy²))` to each side. A source row serves
/// every output row whose disk crosses it: its spans are grown one pixel a
/// side at a time, from the narrowest, and each is folded into the output
/// rows it belongs to as soon as it has their width. That is `O(radius)` work
/// per pixel, holding one row of spans and nothing the size of the image.
///
/// The fold's order (`tests/it/morph_ref.rs` pins it bit for bit): each span
/// from its centre pixel then its taps ascending, the spans from the centre
/// row's then ascending `dy`. An output row meets its source rows in
/// ascending `dy`, so its spans append, but for the centre row's, which goes
/// in front.
///
/// Past the image a row is its edge row again, with a narrower span: of the
/// same pixels, so it changes nothing after the edge row's own. Before it, it
/// may be the first with a tie's bits, and only then (`ORDERED`) is it folded,
/// once for each width a span has inside the image.
#[derive(Clone, Copy)]
struct DiskExtreme<'a, T, const MIN: bool, const ORDERED: bool> {
    rows: &'a [&'a [T]],
    channels: usize,
    radius: usize,
}

impl<T: MorphElement, const MIN: bool, const ORDERED: bool> SimdKernel
    for DiskExtreme<'_, T, MIN, ORDERED>
{
    type Output = Vec<T>;

    #[inline(always)]
    fn run(self) -> Vec<T> {
        let Self {
            rows,
            channels,
            radius,
        } = self;
        let (h, len) = (rows.len(), rows[0].len());
        // A tap further out than the far edge is that edge again.
        let widest = radius.min(len / channels - 1);
        let reach_at = |dy: usize| (radius * radius - dy * dy).isqrt().min(widest);
        // Looked up as far as the image has rows, and past them computed: a
        // disk may be far larger than the image.
        let table: Vec<usize> = (0..=radius.min(h)).map(reach_at).collect();
        let half = |dy: usize| table.get(dy).copied().unwrap_or_else(|| reach_at(dy));

        let mut padded = vec![T::default(); len + 2 * widest * channels];
        let mut span = vec![T::default(); len];
        let mut from_centre = vec![T::default(); len];
        let mut out = vec![T::default(); h * len];
        // Source rows as `j - radius`, the first repeated above the image.
        for j in if ORDERED { 0 } else { radius }..radius + h {
            let source = j.max(radius);
            // The output rows lie from `near` to `far` rows away.
            let near = source - j;
            let far = radius.min(near + h - 1);
            let is_new = |dy: usize| dy == radius || half(dy) != half(dy + 1);
            if near > 0 && !(near..=far).any(is_new) {
                continue;
            }
            let row = rows[source - radius];
            replicate_edges(row, channels, &mut padded);
            span.copy_from_slice(row);
            let mut reach = 0;
            for dy in (near..=far).rev() {
                while reach < half(dy) {
                    reach += 1;
                    let left = &padded[(widest - reach) * channels..][..len];
                    let right = &padded[(widest + reach) * channels..][..len];
                    for ((span, &l), &r) in span.iter_mut().zip(left).zip(right) {
                        *span = pick::<T, MIN, ORDERED>(pick::<T, MIN, ORDERED>(l, *span), r);
                    }
                }
                let spans = if ORDERED {
                    fold_rows::<T, MIN, ORDERED>(&mut from_centre, row, &span);
                    &from_centre
                } else {
                    &span
                };
                // The output rows this one lies `dy` above, then `dy` below.
                let below = if dy > 0 { j.checked_sub(dy) } else { None };
                for y in [Some(j + dy), below].into_iter().flatten() {
                    let Some(y) = y.checked_sub(radius).filter(|&y| y < h) else {
                        continue;
                    };
                    let dst = &mut out[y * len..][..len];
                    let topmost = if ORDERED { y } else { y.max(radius) };
                    if j == topmost {
                        // The first row `y` meets.
                        dst.copy_from_slice(spans);
                    } else if dy == 0 {
                        for (dst, &s) in dst.iter_mut().zip(spans) {
                            *dst = pick::<T, MIN, ORDERED>(s, *dst);
                        }
                    } else {
                        for (dst, &s) in dst.iter_mut().zip(spans) {
                            *dst = pick::<T, MIN, ORDERED>(*dst, s);
                        }
                    }
                }
            }
        }
        out
    }
}
