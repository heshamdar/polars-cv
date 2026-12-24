//! Does loop filtering on webp lossy images
//!
//! An edge is filtered whole, 16 luma or 8 chroma samples at a time: no sample
//! along an edge depends on another, so every step is a loop over the edge that
//! compiles to vector instructions. All values fit 8 bits with saturation, as
//! the specification has it.

/// The eight samples across an edge, `p3 p2 p1 p0 | q0 q1 q2 q3`, for each of
/// 16 positions along it.
type Edge = [[u8; 16]; 8];

/// What decides, at each position along an edge, whether and how to filter
/// (section 15.2 and 15.3 of the specification).
#[derive(Clone, Copy)]
pub(crate) struct Limits {
    pub(crate) hev_threshold: u8,
    pub(crate) interior_limit: u8,
    pub(crate) edge_limit: u8,
}

/// Unsigned sample to signed
#[inline(always)]
fn u2s(val: u8) -> i8 {
    (val ^ 0x80) as i8
}

/// Signed sample to unsigned
#[inline(always)]
fn s2u(val: i8) -> u8 {
    val as u8 ^ 0x80
}

/// All ones where `keep`, for masking a filter value.
#[inline(always)]
fn mask(keep: bool) -> i8 {
    -i8::from(keep)
}

/// The simple filter's threshold, which the normal filter applies too.
#[inline(always)]
fn within_edge_limit([p1, p0, q0, q1]: [u8; 4], edge_limit: u8) -> bool {
    // A sum past 255 is past every limit, which are at most 193.
    let step = p0.abs_diff(q0);
    step.saturating_add(step)
        .saturating_add(p1.abs_diff(q1) / 2)
        <= edge_limit
}

/// `c(c(p1 - q1) + 3 * (q0 - p0))`, `outer` being the first term. Adding the
/// saturated step three times over saturates where the exact sum does.
#[inline(always)]
fn filter_value(outer: i8, p0: i8, q0: i8) -> i8 {
    let step = q0.saturating_sub(p0);
    outer
        .saturating_add(step)
        .saturating_add(step)
        .saturating_add(step)
}

/// The simple filter of section 15.2: adjusts the two samples at the edge.
#[inline(always)]
pub(crate) fn simple(edge: &mut Edge, limits: Limits) {
    let [_, _, p1s, p0s, q0s, q1s, _, _] = edge;
    for i in 0..16 {
        let on = mask(within_edge_limit(
            [p1s[i], p0s[i], q0s[i], q1s[i]],
            limits.edge_limit,
        ));
        let [p1, p0, q0, q1] = [p1s[i], p0s[i], q0s[i], q1s[i]].map(u2s);
        let w = filter_value(p1.saturating_sub(q1), p0, q0) & on;
        q0s[i] = s2u(q0.saturating_sub(w.saturating_add(4) >> 3));
        p0s[i] = s2u(p0.saturating_add(w.saturating_add(3) >> 3));
    }
}

/// Where the normal filter applies, and where the variance at the edge is high.
#[inline(always)]
fn normal_masks(edge: &Edge, limits: Limits) -> ([i8; 16], [i8; 16]) {
    let [p3s, p2s, p1s, p0s, q0s, q1s, q2s, q3s] = edge;
    let (mut on, mut high_variance) = ([0; 16], [0; 16]);
    for i in 0..16 {
        let inner = p1s[i].abs_diff(p0s[i]).max(q1s[i].abs_diff(q0s[i]));
        let widest = inner
            .max(p3s[i].abs_diff(p2s[i]))
            .max(p2s[i].abs_diff(p1s[i]))
            .max(q3s[i].abs_diff(q2s[i]))
            .max(q2s[i].abs_diff(q1s[i]));
        let steep = within_edge_limit([p1s[i], p0s[i], q0s[i], q1s[i]], limits.edge_limit);
        on[i] = mask(steep) & mask(widest <= limits.interior_limit);
        high_variance[i] = mask(inner > limits.hev_threshold);
    }
    (on, high_variance)
}

/// The normal filter of section 15.3 at an edge between subblocks.
#[inline(always)]
pub(crate) fn subblock(edge: &mut Edge, limits: Limits) {
    let (on, high_variance) = normal_masks(edge, limits);
    let [_, _, p1s, p0s, q0s, q1s, _, _] = edge;
    for i in 0..16 {
        let [p1, p0, q0, q1] = [p1s[i], p0s[i], q0s[i], q1s[i]].map(u2s);
        let outer = p1.saturating_sub(q1) & high_variance[i];
        let w = filter_value(outer, p0, q0) & on[i];
        let a = w.saturating_add(4) >> 3;
        q0s[i] = s2u(q0.saturating_sub(a));
        p0s[i] = s2u(p0.saturating_add(w.saturating_add(3) >> 3));
        let a = ((a + 1) >> 1) & !high_variance[i];
        q1s[i] = s2u(q1.saturating_sub(a));
        p1s[i] = s2u(p1.saturating_add(a));
    }
}

/// The normal filter of section 15.3 at an edge between macroblocks.
#[inline(always)]
pub(crate) fn macroblock(edge: &mut Edge, limits: Limits) {
    let (on, high_variance) = normal_masks(edge, limits);
    let [_, p2s, p1s, p0s, q0s, q1s, q2s, _] = edge;
    for i in 0..16 {
        let [p2, p1, p0] = [p2s[i], p1s[i], p0s[i]].map(u2s);
        let [q0, q1, q2] = [q0s[i], q1s[i], q2s[i]].map(u2s);
        let w = filter_value(p1.saturating_sub(q1), p0, q0) & on[i];

        // Of these two filters one has the value and the other nothing.
        let sharp = w & high_variance[i];
        let flat = i16::from(w & !high_variance[i]);
        let taps = |weight: i16| ((weight * flat + 63) >> 7) as i8;

        let near = taps(27);
        q0s[i] = s2u(q0.saturating_sub(near + (sharp.saturating_add(4) >> 3)));
        p0s[i] = s2u(p0.saturating_add(near + (sharp.saturating_add(3) >> 3)));
        let middle = taps(18);
        q1s[i] = s2u(q1.saturating_sub(middle));
        p1s[i] = s2u(p1.saturating_add(middle));
        let far = taps(9);
        q2s[i] = s2u(q2.saturating_sub(far));
        p2s[i] = s2u(p2.saturating_add(far));
    }
}

/// Puts the even bytes before the odd ones, which moves the lowest bit of a
/// byte's index to its top. Three times over, that turns rows of eight samples
/// into the eight columns.
#[inline(always)]
fn unzip(from: &Edge) -> Edge {
    let mut to = [[0; 16]; 8];
    let (even, odd) = to.as_flattened_mut().split_at_mut(64);
    for ((even, odd), pair) in even
        .iter_mut()
        .zip(odd)
        .zip(from.as_flattened().chunks_exact(2))
    {
        (*even, *odd) = (pair[0], pair[1]);
    }
    to
}

/// Undoes [`unzip`].
#[inline(always)]
fn zip(from: &Edge) -> Edge {
    let mut to = [[0; 16]; 8];
    let (even, odd) = from.as_flattened().split_at(64);
    for ((even, odd), pair) in even
        .iter()
        .zip(odd)
        .zip(to.as_flattened_mut().chunks_exact_mut(2))
    {
        (pair[0], pair[1]) = (*even, *odd);
    }
    to
}

/// Filters the vertical edge left of the 16 samples that start at `at` and lie
/// `stride` apart, in one plane or half of them in each of two.
#[inline(always)]
pub(crate) fn vertical_edge<const PLANES: usize>(
    planes: [&mut [u8]; PLANES],
    at: usize,
    stride: usize,
    filter: impl FnOnce(&mut Edge),
) {
    let height = 16 / PLANES;
    let across = planes.map(|plane| &mut plane[at - 4..][..(height - 1) * stride + 8]);
    let mut rows = [[0; 16]; 8];
    for (i, row) in rows.as_flattened_mut().chunks_exact_mut(8).enumerate() {
        row.copy_from_slice(&across[i / height][i % height * stride..][..8]);
    }
    let mut edge = unzip(&unzip(&unzip(&rows)));
    filter(&mut edge);
    let rows = zip(&zip(&zip(&edge)));
    for (i, row) in rows.as_flattened().chunks_exact(8).enumerate() {
        across[i / height][i % height * stride..][..8].copy_from_slice(row);
    }
}

/// Filters the horizontal edge above the 16 samples that start at `at`, in one
/// plane or half of them in each of two.
#[inline(always)]
pub(crate) fn horizontal_edge<const PLANES: usize>(
    planes: [&mut [u8]; PLANES],
    at: usize,
    stride: usize,
    filter: impl FnOnce(&mut Edge),
) {
    let width = 16 / PLANES;
    let mut across = planes.map(|plane| &mut plane[at - 4 * stride..][..7 * stride + width]);
    let mut edge = [[0; 16]; 8];
    for (i, samples) in edge.iter_mut().enumerate() {
        for (samples, plane) in samples.chunks_exact_mut(width).zip(&across) {
            samples.copy_from_slice(&plane[i * stride..][..width]);
        }
    }
    filter(&mut edge);
    for (i, samples) in edge.iter().enumerate() {
        for (samples, plane) in samples.chunks_exact(width).zip(&mut across) {
            plane[i * stride..][..width].copy_from_slice(samples);
        }
    }
}
