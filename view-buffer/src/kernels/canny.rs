//! Canny edge detection.
//!
//! The edge map is OpenCV's, pixel for pixel. One pass streams the gradient
//! and its suppression through three rows, so what the kernel holds of the
//! image is one byte per pixel, the map the hysteresis then walks. Every loop
//! over a row writes one slice and has no branch on a value, which is what
//! lets the compiler vectorise it; the map is scanned in blocks, since most
//! of an image is no edge.

use crate::core::buffer::ViewBuffer;
use crate::core::convert::CastFrom;
use crate::core::dispatch::{dispatch, SimdKernel};
use crate::core::dtype::{with_dtype, ViewType};
use crate::ops::color::color_channels;

/// Canny edge detection, computed as `cv2.Canny(image, low, high)` computes it
/// (aperture 3, L1 gradient) — `tests/reference/test_canny_ref.py` holds the
/// two to the same edge map, pixel for pixel:
///
/// 1. 3×3 Sobel `dx`, `dy` with a replicated border, and no pre-blur (blur
///    first with `.blur()`, as with OpenCV). A multi-channel input takes, per
///    pixel, the colour channel whose `|dx| + |dy|` is largest (the first on a
///    tie); an alpha channel
///    ([`color_channels`](crate::ops::color::color_channels)) is not an input.
/// 2. Non-maximum suppression over four directions, chosen by OpenCV's
///    fixed-point tangent test (`|dy|·2¹⁵` against `|dx|·TG22`), with its
///    asymmetric comparisons (`>` towards one neighbour, `>=` towards the
///    other; `>` both ways on a diagonal). Magnitude outside the image is 0.
/// 3. Double threshold (`m > low` is a candidate, `m > high` a seed; a low
///    threshold above the high one is swapped) and 8-connected hysteresis.
///
/// An 8-bit image runs in `i16` and a 16-bit one in `i32`, exactly; other
/// dtypes run the same definition in `f64` ([`Gradient`]).
/// Output is U8 `[H, W, 1]`, 0 or 255.
pub(crate) fn apply_canny(buf: ViewBuffer, low_threshold: f32, high_threshold: f32) -> ViewBuffer {
    let buf = buf.to_dense_rows();
    let shape = buf.shape();
    let (h, w) = (shape[0], shape[1]);
    let channels = shape.get(2).copied().unwrap_or(1);
    let (low, high) = {
        let (a, b) = (f64::from(low_threshold), f64::from(high_threshold));
        if a > b {
            (b, a)
        } else {
            (a, b)
        }
    };
    let edges = if h == 0 || w == 0 {
        Vec::new()
    } else {
        with_dtype!(buf.dtype(), S => dispatch(Canny::<S> {
            rows: &buf
                .dense_rows::<S>()
                .expect("a rank-2 or rank-3 buffer has packed rows after to_dense_rows"),
            width: w,
            channels,
            low,
            high,
        }))
    };
    ViewBuffer::from_vec_with_shape(edges, vec![h, w, 1])
}

/// An element type Canny reads, and the arithmetic its gradient takes.
trait CannySource: ViewType {
    /// The narrowest type a 3×3 Sobel over `Self` is exact in, `f64` where
    /// none is.
    type Gradient: Gradient + CastFrom<Self>;
}

macro_rules! canny_source {
    ($($source:ty => $gradient:ty),+ $(,)?) => {$(
        impl CannySource for $source {
            type Gradient = $gradient;
        }
    )+};
}
canny_source!(
    u8 => i16, i8 => i16,
    u16 => i32, i16 => i32,
    u32 => f64, i32 => f64, u64 => f64, i64 => f64,
    f32 => f64, f64 => f64,
);

/// A gradient component or magnitude.
trait Gradient:
    ViewType + Default + PartialOrd + std::ops::Add<Output = Self> + std::ops::Sub<Output = Self>
{
    fn abs(self) -> Self;

    /// Which way the gradient (`ax`, `ay`, both `>= 0`) leans: within 22.5° of
    /// horizontal, within 22.5° of vertical. OpenCV's test, `ay · 2¹⁵` against
    /// `ax · TG22` and `ax · (TG22 + 2¹⁶)`.
    fn leans(ax: Self, ay: Self) -> (bool, bool);

    /// The `t` for which `m > t` holds for the same magnitudes `m >= 0` as
    /// `m > threshold` does.
    fn threshold(threshold: f64) -> Self;

    /// `if take { a } else { b }`, on the bits: a compiler vectorises this
    /// where the `if` would become a conditional store.
    fn select(take: bool, a: Self, b: Self) -> Self;
}

/// OpenCV's `(int)(tan(22.5°) · 2¹⁵ + 0.5)`.
const TG22: u16 = 13573;

macro_rules! integer_gradient {
    ($($t:ty),+) => {$(
        impl Gradient for $t {
            #[inline(always)]
            fn abs(self) -> Self {
                // Never the type's minimum: a Sobel sum is far from it.
                self.wrapping_abs()
            }
            #[inline(always)]
            fn leans(ax: Self, ay: Self) -> (bool, bool) {
                // `ax` is at most 4 · 65535, so the product fits a u32. For
                // integers, `ay · 2¹⁵ < p` is `ay < ceil(p / 2¹⁵)` and
                // `ay · 2¹⁵ > p` is `ay > floor(p / 2¹⁵)`.
                let p = ax as u32 * u32::from(TG22);
                let (floor, ceil) = ((p >> 15) as Self, ((p + 0x7FFF) >> 15) as Self);
                (ay < ceil, ay > floor + 2 * ax)
            }
            #[inline(always)]
            fn threshold(threshold: f64) -> Self {
                if threshold.is_nan() {
                    // Nothing is above a NaN, nor above this.
                    return Self::MAX;
                }
                threshold.floor() as Self
            }
            #[inline(always)]
            fn select(take: bool, a: Self, b: Self) -> Self {
                b ^ ((a ^ b) & -Self::from(take))
            }
        }
    )+};
}
integer_gradient!(i16, i32);

impl Gradient for f64 {
    #[inline(always)]
    fn abs(self) -> Self {
        f64::abs(self)
    }
    #[inline(always)]
    fn leans(ax: Self, ay: Self) -> (bool, bool) {
        let (ay, tg22x) = (ay * 32768.0, ax * f64::from(TG22));
        (ay < tg22x, ay > tg22x + ax * 2.0 * 32768.0)
    }
    #[inline(always)]
    fn threshold(threshold: f64) -> Self {
        threshold
    }
    #[inline(always)]
    fn select(take: bool, a: Self, b: Self) -> Self {
        let (a, b) = (a.to_bits(), b.to_bits());
        f64::from_bits(b ^ ((a ^ b) & u64::from(take).wrapping_neg()))
    }
}

/// One channel of three consecutive source rows, row `j` in slot `j % 3`.
struct Plane<G> {
    /// The row with its edge pixels repeated once to each side.
    source: [Vec<G>; 3],
    /// Each pixel's `[1, 2, 1]` sum along the row.
    smooth: [Vec<G>; 3],
}

/// A row's gradient: per pixel, that of its strongest channel.
struct GradientRow<G> {
    x: Vec<G>,
    y: Vec<G>,
    /// `|x| + |y|`, with a zero to each side.
    magnitude: Vec<G>,
}

/// Canny over packed rows of `channels` interleaved values; see
/// [`apply_canny`].
#[derive(Clone, Copy)]
struct Canny<'a, S> {
    rows: &'a [&'a [S]],
    width: usize,
    channels: usize,
    low: f64,
    high: f64,
}

/// What the map holds of a pixel: no edge.
const NONE: u8 = 0;
/// A local maximum above the low threshold, an edge if it touches one.
const WEAK: u8 = 1;
/// An edge.
const EDGE: u8 = 2;

impl<S: CannySource> SimdKernel for Canny<'_, S> {
    type Output = Vec<u8>;

    #[inline(always)]
    fn run(self) -> Vec<u8> {
        let (h, w) = (self.rows.len(), self.width);
        // One pixel wider than the image on every side, so no neighbour of a
        // pixel needs a bounds test; whole blocks, for `link_edges`.
        let stride = w + 2;
        let mut map = vec![NONE; ((h + 2) * stride).next_multiple_of(BLOCK)];
        self.mark_maxima(&mut map);
        link_edges(&mut map, stride);
        let mut edges = Vec::with_capacity(h * w);
        for row in map.chunks_exact(stride).skip(1).take(h) {
            edges.extend(row[1..=w].iter().map(|&e| if e == EDGE { 255 } else { 0 }));
        }
        edges
    }
}

impl<S: CannySource> Canny<'_, S> {
    /// The gradient and its suppression: every pixel that is a local maximum
    /// above the low threshold is marked in `map`, [`EDGE`] if above the high
    /// one and [`WEAK`] if not.
    #[inline(always)]
    fn mark_maxima(&self, map: &mut [u8]) {
        let (h, w) = (self.rows.len(), self.width);
        let [low, high] = [self.low, self.high].map(S::Gradient::threshold);
        let zeros = |len: usize| vec![S::Gradient::default(); len];
        let gradient_row = || GradientRow {
            x: zeros(w),
            y: zeros(w),
            magnitude: zeros(w + 2),
        };
        let mut planes: Vec<Plane<S::Gradient>> = (0..color_channels(self.channels))
            .map(|_| Plane {
                source: [(); 3].map(|()| zeros(w + 2)),
                smooth: [(); 3].map(|()| zeros(w)),
            })
            .collect();
        // Of row `y` in slot `y % 3`; the row above the image is zero.
        let mut gradients = [(); 3].map(|()| gradient_row());
        let mut channel = gradient_row();
        let mut across = zeros(w + 2);

        // Source rows as `j - 1`, the edge rows repeated once past the image.
        // Row `j` completes the gradient of row `y = j - 2`, and that one the
        // neighbours of row `y - 1`'s magnitudes.
        for j in 0..h + 3 {
            if j < h + 2 {
                let row = self.rows[j.saturating_sub(1).min(h - 1)];
                for (k, plane) in planes.iter_mut().enumerate() {
                    plane.load(j % 3, row, self.channels, k);
                }
            }
            let Some(y) = j.checked_sub(2) else { continue };
            let strongest = &mut gradients[y % 3];
            if y < h {
                for (k, plane) in planes.iter().enumerate() {
                    if k == 0 {
                        plane.sobel(j, &mut across, strongest);
                    } else {
                        plane.sobel(j, &mut across, &mut channel);
                        strongest.keep_stronger(&channel);
                    }
                }
            } else {
                strongest.magnitude.fill(S::Gradient::default());
            }
            let Some(y) = y.checked_sub(1) else { continue };
            let [above, row, below] = [y + 2, y, y + 1].map(|y| &gradients[y % 3]);
            let marks = &mut map[(y + 1) * (w + 2) + 1..][..w];
            row.suppress(&above.magnitude, &below.magnitude, low, high, marks);
        }
    }
}

impl<G: Gradient> Plane<G> {
    /// Read channel `k` of `row` into `slot`.
    #[inline(always)]
    fn load<S: ViewType>(&mut self, slot: usize, row: &[S], channels: usize, k: usize)
    where
        G: CastFrom<S>,
    {
        let source = &mut self.source[slot][..];
        let w = source.len() - 2;
        // The stride a constant where it is a common one: the compiler then
        // reads whole vectors of pixels.
        match channels {
            1 => load_channel::<S, G>(row, 1, k, &mut source[1..=w]),
            3 => load_channel::<S, G>(row, 3, k, &mut source[1..=w]),
            4 => load_channel::<S, G>(row, 4, k, &mut source[1..=w]),
            _ => load_channel::<S, G>(row, channels, k, &mut source[1..=w]),
        }
        (source[0], source[w + 1]) = (source[1], source[w]);
        let taps = source[..w].iter().zip(&source[1..=w]).zip(&source[2..]);
        for (smooth, ((&a, &b), &c)) in self.smooth[slot].iter_mut().zip(taps) {
            *smooth = a + (b + b) + c;
        }
    }

    /// The gradient of the middle one of the rows `j - 2`, `j - 1` and `j`.
    /// `across` is scratch as wide as a source row.
    #[inline(always)]
    fn sobel(&self, j: usize, across: &mut [G], to: &mut GradientRow<G>) {
        // One output a loop: with several the compiler gives up proving that
        // they do not overlap.
        let [up, mid, down] = [j + 1, j + 2, j].map(|j| &self.source[j % 3]);
        for (((sum, &u), &m), &d) in across.iter_mut().zip(up).zip(mid).zip(down) {
            *sum = u + (m + m) + d;
        }
        for ((x, &left), &right) in to.x.iter_mut().zip(&*across).zip(&across[2..]) {
            *x = right - left;
        }
        let [up, down] = [j + 1, j].map(|j| &self.smooth[j % 3]);
        for ((y, &u), &d) in to.y.iter_mut().zip(up).zip(down) {
            *y = d - u;
        }
        for ((m, &x), &y) in to.magnitude[1..].iter_mut().zip(&to.x).zip(&to.y) {
            *m = x.abs() + y.abs();
        }
    }
}

/// `to[x]` is element `k` of pixel `x` of a row of `channels` a pixel.
#[inline(always)]
fn load_channel<S: Copy, G: CastFrom<S>>(row: &[S], channels: usize, k: usize, to: &mut [G]) {
    for (to, pixel) in to.iter_mut().zip(row.chunks_exact(channels)) {
        *to = G::cast_from(pixel[k]);
    }
}

impl<G: Gradient> GradientRow<G> {
    /// Take `other`'s gradient wherever it is the stronger; a tie keeps this
    /// one.
    #[inline(always)]
    fn keep_stronger(&mut self, other: &GradientRow<G>) {
        let w = self.x.len();
        let mine = &mut self.magnitude[1..=w];
        let theirs = &other.magnitude[1..=w];
        for (to, from) in [(&mut self.x, &other.x), (&mut self.y, &other.y)] {
            for (((to, &from), &m), &than) in to.iter_mut().zip(from).zip(theirs).zip(&*mine) {
                *to = G::select(m > than, from, *to);
            }
        }
        for (than, &m) in mine.iter_mut().zip(theirs) {
            *than = G::select(m > *than, m, *than);
        }
    }

    /// Non-maximum suppression and the two thresholds: `marks[x]` says what
    /// pixel `x` of this row is, given the magnitudes above and below it.
    #[inline(always)]
    fn suppress(&self, above: &[G], below: &[G], low: G, high: G, marks: &mut [u8]) {
        for (i, marks) in marks.chunks_mut(SPAN).enumerate() {
            let (at, len) = (i * SPAN, marks.len());
            let magnitude = &self.magnitude[at..][..len + 2];
            // Most spans of a photograph hold nothing above the threshold.
            let candidate = |any, &m: &G| any | (m > low);
            if !magnitude[1..=len].iter().fold(false, candidate) {
                continue;
            }
            let (gx, gy) = (&self.x[at..][..len], &self.y[at..][..len]);
            let (above, below) = (&above[at..][..len + 2], &below[at..][..len + 2]);
            for x in 0..len {
                let (dx, dy, m) = (gx[x], gy[x], magnitude[x + 1]);
                let (horizontal, vertical) = G::leans(dx.abs(), dy.abs());
                let rising = (dx < G::default()) != (dy < G::default());
                let in_row = (m > magnitude[x]) & (m >= magnitude[x + 2]);
                let in_column = (m > above[x + 1]) & (m >= below[x + 1]);
                let in_rising = (m > above[x + 2]) & (m > below[x]);
                let in_falling = (m > above[x]) & (m > below[x + 2]);
                let is_maximum = (horizontal & in_row)
                    | (vertical & in_column)
                    | (!horizontal & !vertical & ((rising & in_rising) | (!rising & in_falling)));
                let kept = is_maximum & (m > low);
                marks[x] = u8::from(kept) + u8::from(kept & (m > high));
            }
        }
    }
}

/// Pixels [`GradientRow::suppress`] looks at or passes over together (with 64
/// a photograph's suppression took a quarter longer, with 128 two thirds).
const SPAN: usize = 32;

/// Pixels [`link_edges`] passes over together.
const BLOCK: usize = 64;

/// Hysteresis: turn every [`WEAK`] pixel that an [`EDGE`] reaches through
/// 8-connected weak ones into an edge.
///
/// The scan is for the weak pixels, fewer than the edges: one with an edge
/// beside it starts a flood, and every weak pixel an edge reaches is reached
/// from such a one. Finding them a word at a time is what makes the scan
/// cheap (pixel by pixel, it added 45 to 75% to the whole kernel's time).
#[inline(always)]
fn link_edges(map: &mut [u8], stride: usize) {
    let mut stack: Vec<usize> = Vec::new();
    for block in (0..map.len()).step_by(BLOCK) {
        if map[block..][..BLOCK]
            .iter()
            .fold(0, |any, &mark| any | mark)
            & WEAK
            == 0
        {
            continue;
        }
        for start in (block..block + BLOCK).step_by(8) {
            let word: [u8; 8] = std::array::from_fn(|i| map[start + i]);
            let mut weak = u64::from_le_bytes(word) & u64::from_le_bytes([WEAK; 8]);
            while let Some(bit) = take_lowest(&mut weak) {
                let i = start + bit / 8;
                // An earlier flood may have reached it since the word was read.
                if map[i] == WEAK && neighbours(map, stride, i, EDGE) != 0 {
                    map[i] = EDGE;
                    stack.push(i);
                }
                while let Some(i) = stack.pop() {
                    let mut weak = neighbours(map, stride, i, WEAK);
                    while let Some(bit) = take_lowest(&mut weak) {
                        let n = i - stride - 1 + bit % 8 * stride + bit / 8;
                        map[n] = EDGE;
                        stack.push(n);
                    }
                }
            }
        }
    }
}

/// Clear the lowest set bit and return its position.
#[inline(always)]
fn take_lowest(bits: &mut u64) -> Option<usize> {
    let lowest = bits.trailing_zeros() as usize;
    if *bits == 0 {
        return None;
    }
    *bits &= *bits - 1;
    Some(lowest)
}

/// Which of the 3×3 pixels around `i` are marked `mark` ([`WEAK`] or
/// [`EDGE`], one bit each): bit `8 * column + row` of the result.
#[inline(always)]
fn neighbours(map: &[u8], stride: usize, i: usize, mark: u8) -> u64 {
    let row = |i: usize| {
        let around = u32::from_le_bytes([map[i - 1], map[i], map[i + 1], 0]);
        (around >> mark.trailing_zeros()) & 0x01_01_01
    };
    u64::from(row(i - stride) | row(i) << 1 | row(i + stride) << 2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::dtype::DType;

    // The kernel this one replaced, kept as the oracle: whole padded planes,
    // `i32` for u8 and `f64` for every other dtype, one pixel at a time.

    /// The arithmetic Canny needs: `i32` for u8 input (OpenCV's own), `f64` for
    /// every other dtype. Both are exact on integer input.
    trait CannyNum:
        Copy
        + Default
        + PartialOrd
        + std::ops::Add<Output = Self>
        + std::ops::Sub<Output = Self>
        + std::ops::Mul<Output = Self>
    {
        const TWO: Self;
        /// OpenCV's `TG22 = (int)(tan(22.5°) · 2¹⁵ + 0.5)`.
        const TG22: Self;
        const SHIFT: Self; // 2¹⁵
        fn abs(self) -> Self;
        fn above(self, threshold: f64) -> bool;
    }

    impl CannyNum for i32 {
        const TWO: Self = 2;
        const TG22: Self = 13573;
        const SHIFT: Self = 1 << 15;
        fn abs(self) -> Self {
            i32::abs(self)
        }
        fn above(self, threshold: f64) -> bool {
            f64::from(self) > threshold
        }
    }

    impl CannyNum for f64 {
        const TWO: Self = 2.0;
        const TG22: Self = 13573.0;
        const SHIFT: Self = 32768.0;
        fn abs(self) -> Self {
            f64::abs(self)
        }
        fn above(self, threshold: f64) -> bool {
            self > threshold
        }
    }

    /// Canny over an `[h, w, channels]` image read through `at(flat index)`; see
    /// `apply_canny`. Every plane is padded by one pixel — the source by
    /// replication (Sobel's border), the magnitude by zeros and the edge map by
    /// "not an edge" (OpenCV's) — so no inner loop tests a bound.
    fn canny_core<T: CannyNum>(
        h: usize,
        w: usize,
        channels: usize,
        used: usize,
        at: impl Fn(usize) -> T,
        low: f64,
        high: f64,
    ) -> Vec<u8> {
        if h == 0 || w == 0 {
            return Vec::new();
        }
        let pw = w + 2;
        let padded = |y: usize, x: usize| (y + 1) * pw + (x + 1);

        // 1. Sobel per colour channel on a replicate-padded plane; keep, per
        //    pixel, the channel with the largest |dx| + |dy| (the first on a tie).
        let mut src = vec![T::default(); (h + 2) * pw];
        let mut dx = vec![T::default(); (h + 2) * pw];
        let mut dy = vec![T::default(); (h + 2) * pw];
        let mut mag = vec![T::default(); (h + 2) * pw]; // zero border
        for k in 0..used {
            for py in 0..h + 2 {
                let y = py.saturating_sub(1).min(h - 1);
                for px in 0..pw {
                    let x = px.saturating_sub(1).min(w - 1);
                    src[py * pw + px] = at((y * w + x) * channels + k);
                }
            }
            for y in 0..h {
                let (up, row, down) = (y * pw, (y + 1) * pw, (y + 2) * pw);
                for x in 0..w {
                    let c = x + 1;
                    let gx = (src[up + c + 1] + T::TWO * src[row + c + 1] + src[down + c + 1])
                        - (src[up + c - 1] + T::TWO * src[row + c - 1] + src[down + c - 1]);
                    let gy = (src[down + c - 1] + T::TWO * src[down + c] + src[down + c + 1])
                        - (src[up + c - 1] + T::TWO * src[up + c] + src[up + c + 1]);
                    let m = gx.abs() + gy.abs();
                    let i = row + c;
                    if k == 0 || m > mag[i] {
                        (dx[i], dy[i], mag[i]) = (gx, gy, m);
                    }
                }
            }
        }

        // 2 + 3. Suppression and classification. 0 = candidate, 1 = none, 2 = edge.
        const CANDIDATE: u8 = 0;
        const NONE: u8 = 1;
        const EDGE: u8 = 2;
        let mut map = vec![NONE; (h + 2) * pw];
        let mut stack: Vec<usize> = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let i = padded(y, x);
                let m = mag[i];
                if !m.above(low) {
                    continue;
                }
                let (ax, ay) = (dx[i].abs(), dy[i].abs() * T::SHIFT);
                let tg22x = ax * T::TG22;
                let is_max = if ay < tg22x {
                    m > mag[i - 1] && m >= mag[i + 1]
                } else if ay > tg22x + ax * T::TWO * T::SHIFT {
                    m > mag[i - pw] && m >= mag[i + pw]
                } else if (dx[i] < T::default()) != (dy[i] < T::default()) {
                    m > mag[i - pw + 1] && m > mag[i + pw - 1]
                } else {
                    m > mag[i - pw - 1] && m > mag[i + pw + 1]
                };
                if is_max {
                    if m.above(high) {
                        map[i] = EDGE;
                        stack.push(i);
                    } else {
                        map[i] = CANDIDATE;
                    }
                }
            }
        }

        // Hysteresis: grow every edge through 8-connected candidates. The border
        // is NONE, so a neighbour index never leaves the padded plane.
        while let Some(i) = stack.pop() {
            for n in [
                i - pw - 1,
                i - pw,
                i - pw + 1,
                i - 1,
                i + 1,
                i + pw - 1,
                i + pw,
                i + pw + 1,
            ] {
                if map[n] == CANDIDATE {
                    map[n] = EDGE;
                    stack.push(n);
                }
            }
        }

        let mut edges = Vec::with_capacity(h * w);
        for y in 0..h {
            let row = &map[padded(y, 0)..padded(y, 0) + w];
            edges.extend(row.iter().map(|&e| if e == EDGE { 255u8 } else { 0 }));
        }
        edges
    }

    /// [`apply_canny`] by the oracle.
    fn oracle(buf: &ViewBuffer, low: f64, high: f64) -> Vec<u8> {
        let packed = buf.to_contiguous();
        let (h, w) = (packed.shape()[0], packed.shape()[1]);
        let channels = packed.shape().get(2).copied().unwrap_or(1);
        let used = color_channels(channels);
        let (low, high) = if low > high { (high, low) } else { (low, high) };
        if packed.dtype() == DType::U8 {
            let src = packed.as_slice::<u8>();
            return canny_core::<i32>(h, w, channels, used, |i| i32::from(src[i]), low, high);
        }
        let plane = packed.cast(DType::F64);
        let src = plane.as_slice::<f64>();
        canny_core::<f64>(h, w, channels, used, |i| src[i], low, high)
    }

    fn assert_is_the_oracles(buf: &ViewBuffer, low: f32, high: f32, what: &str) -> Vec<u8> {
        let got = apply_canny(buf.clone(), low, high);
        let (h, w) = (buf.shape()[0], buf.shape()[1]);
        assert_eq!(got.shape(), [h, w, 1]);
        let got = got.as_slice::<u8>().to_vec();
        assert!(
            got == oracle(buf, f64::from(low), f64::from(high)),
            "{what}: {:?} {:?} thresholds {low} {high}",
            buf.dtype(),
            buf.shape()
        );
        got
    }

    /// Blocks, ramps and noise in 0..=1, so that every direction, ties and
    /// chains of weak pixels occur.
    fn scene(h: usize, w: usize, c: usize, seed: u64) -> Vec<f64> {
        let mut state = seed | 1;
        (0..h * w * c)
            .map(|i| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let (y, x, k) = (i / c / w, i / c % w, i % c);
                let block = if (x / 5 + (y + k) / 7) % 2 == 0 {
                    0.5
                } else {
                    0.0
                };
                let ramp = ((3 * x + (2 + k) * y) % 40) as f64 / 100.0;
                let noise = (state % 11) as f64 / 110.0;
                block + ramp + noise
            })
            .collect()
    }

    /// `scene` in each dtype, over its range: `(buffer, threshold scale)`.
    fn every_dtype(scene: &[f64], shape: &[usize]) -> Vec<(ViewBuffer, f32)> {
        macro_rules! ints {
            ($($t:ty: $low:expr, $high:expr);+ $(;)?) => {
                vec![$({
                    let (low, high) = ($low as f64, $high as f64);
                    let data: Vec<$t> =
                        scene.iter().map(|v| (low + v * (high - low)) as $t).collect();
                    let buf = ViewBuffer::from_vec_with_shape(data, shape.to_vec());
                    (buf, ((high - low) / 255.0) as f32)
                }),+]
            };
        }
        ints!(
            u8: 0, 255; i8: -128, 127; u16: 0, 65535; i16: -32768, 32767;
            u32: 0, u32::MAX; i32: i32::MIN, i32::MAX; u64: 0, 1u64 << 60; i64: -1000, 1000;
            f32: 0, 1; f64: -3, 255;
        )
    }

    const THRESHOLDS: [(f32, f32); 3] = [(50.0, 150.0), (400.0, 90.5), (20.25, 21.0)];

    #[test]
    fn every_dtype_channel_count_and_small_size_is_the_oracles() {
        let mut edges = [0usize; 2];
        for size in 1..=70usize {
            for (h, w) in [(size, 1 + size * 7 % 31), (1 + size * 5 % 17, size)] {
                let c = 1 + size % 5;
                let scene = scene(h, w, c, (h * 97 + w) as u64);
                for (buf, scale) in every_dtype(&scene, &[h, w, c]) {
                    for (low, high) in THRESHOLDS {
                        let map = assert_is_the_oracles(&buf, low * scale, high * scale, "small");
                        for e in map {
                            edges[usize::from(e == 255)] += 1;
                        }
                    }
                }
            }
        }
        assert!(edges[0] > 100_000 && edges[1] > 100_000, "{edges:?}");
    }

    #[test]
    fn a_real_size_is_the_oracles() {
        for c in [1, 3, 4] {
            let shape = [241, 323, c];
            let scene = scene(shape[0], shape[1], c, 7);
            for (buf, scale) in every_dtype(&scene, &shape) {
                for (low, high) in THRESHOLDS {
                    assert_is_the_oracles(&buf, low * scale, high * scale, "real");
                }
            }
        }
        // Rank 2, and a frame with no channel, row or column at all.
        let gray: Vec<u8> = (0..63).map(|i| (i * 37 % 251) as u8).collect();
        let rank2 = ViewBuffer::from_vec_with_shape(gray, vec![7, 9]);
        assert_is_the_oracles(&rank2, 50.0, 150.0, "rank 2");
        for shape in [[3, 4, 0], [0, 4, 1], [3, 0, 1]] {
            let empty = ViewBuffer::from_vec_with_shape(Vec::<u8>::new(), shape.to_vec());
            assert_is_the_oracles(&empty, 50.0, 150.0, "empty");
        }
    }

    #[test]
    fn a_strided_view_is_read_as_its_packed_copy() {
        for c in [1usize, 3] {
            let (h, w) = (47, 61);
            for (buf, scale) in every_dtype(&scene(h, w, c, 3), &[h, w, c]) {
                for (what, view) in [
                    ("crop", buf.slice(&[3, 2, 0], &[h - 5, w - 1, c])),
                    ("vertical flip", buf.flip(&[0])),
                    ("horizontal flip", buf.flip(&[1])),
                    ("transpose", buf.permute(&[1, 0, 2])),
                ] {
                    assert_is_the_oracles(&view, 50.0 * scale, 150.0 * scale, what);
                }
            }
        }
    }

    /// Floats an image should not hold, and thresholds nothing passes or
    /// everything does.
    #[test]
    fn awkward_floats_and_thresholds_are_the_oracles() {
        let shape = [37, 41, 3];
        let mut data = scene(shape[0], shape[1], shape[2], 11);
        for (i, v) in data.iter_mut().enumerate() {
            match i % 293 {
                0 => *v = f64::NAN,
                50 => *v = f64::INFINITY,
                100 => *v = f64::NEG_INFINITY,
                150..170 => *v = -0.0,
                200 => *v = f64::MAX,
                _ => {}
            }
        }
        let bytes: Vec<u8> = data.iter().map(|&v| (v * 255.0) as u8).collect();
        let words: Vec<u16> = data.iter().map(|&v| (v * 65535.0) as u16).collect();
        let narrow: Vec<f32> = data.iter().map(|&v| v as f32).collect();
        let bufs = [
            ViewBuffer::from_vec_with_shape(bytes, shape.to_vec()),
            ViewBuffer::from_vec_with_shape(words, shape.to_vec()),
            ViewBuffer::from_vec_with_shape(narrow, shape.to_vec()),
            ViewBuffer::from_vec_with_shape(data, shape.to_vec()),
        ];
        let thresholds = [
            0.3,
            -1.0,
            -0.0,
            1e9,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for buf in &bufs {
            for low in thresholds {
                for high in thresholds {
                    assert_is_the_oracles(buf, low, high, "awkward");
                }
            }
        }
    }

    /// The integer tangent test is the exact comparison, for every `ax` a
    /// 16-bit image can give and every `ay` near a boundary.
    #[test]
    fn an_integer_gradient_leans_as_the_exact_products_say() {
        fn exact(ax: i64, ay: i64) -> (bool, bool) {
            let (ay, tg22x) = (ay << 15, ax * i64::from(TG22));
            (ay < tg22x, ay > tg22x + (ax << 16))
        }
        for ax in 0..=4 * 65535i32 {
            let first = ((i64::from(ax) * i64::from(TG22)) >> 15) as i32;
            for boundary in [first, first + 2 * ax] {
                for ay in (boundary - 2).max(0)..=boundary + 2 {
                    let want = exact(ax.into(), ay.into());
                    assert_eq!(i32::leans(ax, ay), want, "{ax} {ay}");
                    if ax <= 4 * 255 {
                        assert_eq!(i16::leans(ax as i16, ay as i16), want, "{ax} {ay}");
                    }
                }
            }
        }
    }
}
