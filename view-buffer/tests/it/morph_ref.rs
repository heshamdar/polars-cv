//! Naive-reference equivalence tests for the vectorized erode/dilate
//! (separable min/max) kernels.
//!
//! The production kernel uses an interior/border split with per-tap
//! shifted-slice elementwise min/max. These tests preserve the original
//! per-element clamped-gather implementation verbatim as
//! `naive_morph_reference` and assert **exact equality** — including float
//! inputs laced with NaN, bit for bit. One rule changed on purpose since the
//! original: a NaN anywhere in the window is the result (the original kept a
//! NaN incumbent but ignored a NaN candidate), numpy's rule, shared with
//! every op that orders values.
//!
//! The references are defined on one plane. An image of several channels is
//! each of its planes through them (`per_channel`), which is the ops'
//! definition of a multi-channel image.

use view_buffer::core::dtype::ViewType;
use view_buffer::{DType, Footprint, ImageOp, ImageOpKind, ViewBuffer, ViewDto, ViewExpr};

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Min,
    Max,
}

// ---------------------------------------------------------------------------
// Reference implementation (the pre-optimization code, NaN rule aside)
// ---------------------------------------------------------------------------

/// The window's running extreme. A NaN (`x != x`) is the result wherever it
/// sits, the first met kept; otherwise a strict comparison, a tie keeping the
/// incumbent.
#[allow(clippy::eq_op)]
fn pick<T: PartialOrd + Copy>(val: T, candidate: T, kind: Kind) -> T {
    if val != val {
        return val;
    }
    if candidate != candidate {
        return candidate;
    }
    let take = match kind {
        Kind::Min => candidate < val,
        Kind::Max => candidate > val,
    };
    if take {
        candidate
    } else {
        val
    }
}

fn naive_pass<T>(src: &[T], h: usize, w: usize, ksize: u32, kind: Kind) -> Vec<T>
where
    T: Default + Copy + PartialOrd,
{
    let radius = (ksize / 2) as i64;

    // Row pass
    let mut row_out: Vec<T> = vec![T::default(); h * w];
    for y in 0..h {
        for x in 0..w {
            let mut val = src[y * w + x];
            for kx in -radius..=radius {
                let sx = (x as i64 + kx).clamp(0, w as i64 - 1) as usize;
                let candidate = src[y * w + sx];
                val = pick(val, candidate, kind);
            }
            row_out[y * w + x] = val;
        }
    }

    // Column pass
    let mut col_out: Vec<T> = vec![T::default(); h * w];
    for y in 0..h {
        for x in 0..w {
            let mut val = row_out[y * w + x];
            for ky in -radius..=radius {
                let sy = (y as i64 + ky).clamp(0, h as i64 - 1) as usize;
                let candidate = row_out[sy * w + x];
                val = pick(val, candidate, kind);
            }
            col_out[y * w + x] = val;
        }
    }

    col_out
}

fn naive_morph_reference<T>(
    src: &[T],
    h: usize,
    w: usize,
    ksize: u32,
    iterations: u32,
    kind: Kind,
) -> Vec<T>
where
    T: Default + Copy + PartialOrd + Clone,
{
    let mut cur: Vec<T> = src.to_vec();
    for _ in 0..iterations {
        if ksize <= 1 {
            continue; // morph_minmax_pass clones the input unchanged
        }
        cur = naive_pass(&cur, h, w, ksize, kind);
    }
    cur
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn run_morph(buf: ViewBuffer, ksize: u32, iterations: u32, kind: Kind) -> ViewBuffer {
    run_footprint(buf, ksize, iterations, kind, Footprint::Square)
}

fn run_footprint(
    buf: ViewBuffer,
    ksize: u32,
    iterations: u32,
    kind: Kind,
    footprint: Footprint,
) -> ViewBuffer {
    let expr = ViewExpr::new_source(buf);
    let expr = match kind {
        Kind::Min => expr.erode(ksize, iterations, footprint),
        Kind::Max => expr.dilate(ksize, iterations, footprint),
    };
    expr.plan().execute()
}

// ---------------------------------------------------------------------------
// The disk
// ---------------------------------------------------------------------------

/// The disk's half-width at row offset `dy`: `floor(sqrt(r² − dy²))`.
fn half_width(r: i64, dy: i64) -> i64 {
    ((r * r - dy * dy) as u64).isqrt() as i64
}

/// One disk pass, folded in the kernel's order (each row's span from its
/// centre pixel, ascending `dx`; rows ascending `dy` from the centre row's
/// value), so float ties and NaNs compare bit for bit.
fn naive_disk_pass<T: Copy + PartialOrd>(
    src: &[T],
    h: usize,
    w: usize,
    r: i64,
    kind: Kind,
) -> Vec<T> {
    let at = |y: i64, x: i64| {
        src[y.clamp(0, h as i64 - 1) as usize * w + x.clamp(0, w as i64 - 1) as usize]
    };
    let span = |y: i64, x: i64, hw: i64| {
        let mut v = at(y, x);
        for dx in -hw..=hw {
            v = pick(v, at(y, x + dx), kind);
        }
        v
    };
    let mut out = Vec::with_capacity(h * w);
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            let mut val = span(y, x, r);
            for dy in -r..=r {
                val = pick(val, span(y + dy, x, half_width(r, dy)), kind);
            }
            out.push(val);
        }
    }
    out
}

fn naive_disk_reference<T: Copy + PartialOrd>(
    src: &[T],
    h: usize,
    w: usize,
    ksize: u32,
    iterations: u32,
    kind: Kind,
) -> Vec<T> {
    let r = i64::from(ksize / 2);
    let mut cur = src.to_vec();
    for _ in 0..iterations {
        if r > 0 {
            cur = naive_disk_pass(&cur, h, w, r, kind);
        }
    }
    cur
}

/// The definition, order-free: the extreme over every in-image pixel whose
/// unclamped offset lies within Euclidean distance `r` (integers only).
fn brute_disk(src: &[u8], h: usize, w: usize, r: i64, kind: Kind) -> Vec<u8> {
    let mut out = Vec::with_capacity(h * w);
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            let values = (-r..=r)
                .flat_map(|dy| (-r..=r).map(move |dx| (dy, dx)))
                .filter(|(dy, dx)| dy * dy + dx * dx <= r * r)
                .map(|(dy, dx)| {
                    src[(y + dy).clamp(0, h as i64 - 1) as usize * w
                        + (x + dx).clamp(0, w as i64 - 1) as usize]
                });
            out.push(match kind {
                Kind::Min => values.min().unwrap(),
                Kind::Max => values.max().unwrap(),
            });
        }
    }
    out
}

/// `reference` applied to each of `c` interleaved channels on its own.
fn per_channel<T: Copy>(src: &[T], c: usize, reference: impl Fn(&[T]) -> Vec<T>) -> Vec<T> {
    let planes: Vec<Vec<T>> = (0..c)
        .map(|k| reference(&src[k..].iter().copied().step_by(c).collect::<Vec<T>>()))
        .collect();
    (0..src.len()).map(|i| planes[i % c][i / c]).collect()
}

/// The naive reference of either footprint on an `[h, w, c]` image.
fn reference<T: Default + Copy + PartialOrd>(
    src: &[T],
    [h, w, c]: [usize; 3],
    ksize: u32,
    iterations: u32,
    kind: Kind,
    footprint: Footprint,
) -> Vec<T> {
    per_channel(src, c, |plane| match footprint {
        Footprint::Square => naive_morph_reference(plane, h, w, ksize, iterations, kind),
        Footprint::Disk => naive_disk_reference(plane, h, w, ksize, iterations, kind),
    })
}

/// Erode or dilate `data` and require the reference's bits.
fn check_bits<T: ViewType + Default + PartialOrd>(
    data: &[T],
    shape: [usize; 3],
    ksize: u32,
    iterations: u32,
    kind: Kind,
    footprint: Footprint,
) {
    let buf = |v: Vec<T>| ViewBuffer::from_vec_with_shape(v, shape.to_vec());
    let got = run_footprint(buf(data.to_vec()), ksize, iterations, kind, footprint);
    let want = reference(data, shape, ksize, iterations, kind, footprint);
    assert!(
        got.to_blob() == buf(want).to_blob(),
        "{:?} {shape:?} {footprint:?} ksize={ksize} iterations={iterations} {}",
        T::DTYPE,
        if kind == Kind::Min { "erode" } else { "dilate" },
    );
}

/// `n` floats where the fold's order shows: NaNs of two payloads, zeros of
/// both signs, infinities and repeats, at a rate that leaves most windows of
/// a small footprint without a NaN.
fn awkward_floats(n: usize, seed: u64) -> Vec<f64> {
    seeded_values(n, seed)
        .iter()
        .map(|&v| match v {
            0 => f64::NAN,
            1 => -f64::NAN,
            2 => f64::INFINITY,
            3 => f64::NEG_INFINITY,
            4..=60 => 0.0,
            61..=120 => -0.0,
            _ => (v % 7) as f64 - 3.0,
        })
        .collect()
}

/// Deterministic pseudo-random values in [0, 256) (LCG; no rand dep).
fn seeded_values(n: usize, seed: u64) -> Vec<u64> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % 256
        })
        .collect()
}

/// 100x100 binary mask: center square with noise pixels and holes (mirrors
/// the Python reference fixture's structure).
fn binary_mask(h: usize, w: usize) -> Vec<u64> {
    let mut img = vec![0u64; h * w];
    for y in h / 4..3 * h / 4 {
        for x in w / 4..3 * w / 4 {
            img[y * w + x] = 255;
        }
    }
    for (i, v) in seeded_values(h * w, 7).iter().enumerate() {
        if *v < 6 {
            img[i] = 255 - img[i]; // sparse noise + holes
        }
    }
    img
}

macro_rules! check_case {
    ($T:ty, $dtype:expr, $vals:expr, $h:expr, $w:expr, $ksize:expr, $iters:expr, $kind:expr) => {{
        let data: Vec<$T> = $vals.iter().map(|&v| v as $T).collect();
        let buf = ViewBuffer::from_vec_with_shape(data.clone(), vec![$h, $w]);
        let got = run_morph(buf, $ksize, $iters, $kind);
        let want = naive_morph_reference(&data, $h, $w, $ksize, $iters, $kind);
        assert_eq!(got.dtype(), $dtype);
        let got_slice = got.as_slice::<$T>();
        assert_eq!(
            got_slice,
            &want[..],
            "mismatch: dtype={:?} h={} w={} ksize={} iters={} kind={}",
            $dtype,
            $h,
            $w,
            $ksize,
            $iters,
            if $kind == Kind::Min {
                "erode"
            } else {
                "dilate"
            },
        );
    }};
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn morph_matches_naive_reference_all_dtypes() {
    // Down to images narrower than the collapsed window (radius 4 x 4
    // iterations = 16 > 64/4), and even sizes (whose radius is `k / 2`).
    let sizes: &[(usize, usize)] = &[(1, 1), (2, 3), (5, 5), (7, 19), (64, 64)];
    let ksizes: &[u32] = &[1, 2, 3, 4, 5, 9];

    for &(h, w) in sizes {
        let vals = seeded_values(h * w, (h * 100 + w) as u64);
        for &ksize in ksizes {
            for iters in [0u32, 1, 2, 3, 4] {
                for kind in [Kind::Min, Kind::Max] {
                    check_case!(u8, DType::U8, vals, h, w, ksize, iters, kind);
                    check_case!(u16, DType::U16, vals, h, w, ksize, iters, kind);
                    check_case!(i32, DType::I32, vals, h, w, ksize, iters, kind);
                    check_case!(f32, DType::F32, vals, h, w, ksize, iters, kind);
                    check_case!(f64, DType::F64, vals, h, w, ksize, iters, kind);
                }
            }
        }
    }
}

#[test]
fn morph_matches_naive_reference_binary_mask() {
    let (h, w) = (100, 100);
    let vals = binary_mask(h, w);
    for &ksize in &[3u32, 5] {
        for iters in [1u32, 2, 4] {
            for kind in [Kind::Min, Kind::Max] {
                check_case!(u8, DType::U8, vals, h, w, ksize, iters, kind);
            }
        }
    }
}

#[test]
fn morph_matches_naive_reference_with_nans() {
    // A NaN anywhere in a window is the result. Compare bit patterns so NaN
    // slots are checked too.
    let (h, w) = (16, 16);
    let mut data: Vec<f32> = seeded_values(h * w, 3).iter().map(|&v| v as f32).collect();
    for i in (0..h * w).step_by(13) {
        data[i] = f32::NAN;
    }

    for (ksize, iters) in [(3u32, 1u32), (5, 1), (3, 2), (3, 4), (5, 3)] {
        for kind in [Kind::Min, Kind::Max] {
            let buf = ViewBuffer::from_vec_with_shape(data.clone(), vec![h, w]);
            let got = run_morph(buf, ksize, iters, kind);
            let want = naive_morph_reference(&data, h, w, ksize, iters, kind);
            let got_slice = got.as_slice::<f32>();
            for (i, (g, e)) in got_slice.iter().zip(&want).enumerate() {
                assert!(
                    g.to_bits() == e.to_bits(),
                    "NaN-case bit mismatch at {i}: {g:?} vs {e:?} \
                     (ksize={ksize}, iters={iters}, kind={})",
                    if kind == Kind::Min { "erode" } else { "dilate" },
                );
            }
        }
    }
}

/// Signed zeros compare equal, so which one a min/max keeps depends on the
/// order it meets them in. Iterated passes must keep the same ones.
#[test]
fn morph_matches_naive_reference_with_signed_zeros() {
    let (h, w) = (12, 17);
    let data: Vec<f64> = seeded_values(h * w, 11)
        .iter()
        .map(|&v| match v % 4 {
            0 => 0.0,
            1 => -0.0,
            2 => v as f64,
            _ => -(v as f64),
        })
        .collect();
    for (ksize, iters) in [(3u32, 2u32), (3, 4), (5, 2), (5, 3)] {
        for kind in [Kind::Min, Kind::Max] {
            let buf = ViewBuffer::from_vec_with_shape(data.clone(), vec![h, w]);
            let got = run_morph(buf, ksize, iters, kind);
            let want = naive_morph_reference(&data, h, w, ksize, iters, kind);
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(got.as_slice::<f64>()),
                bits(&want),
                "signed zeros: ksize={ksize} iters={iters}"
            );
        }
    }
}

macro_rules! check_disk {
    ($T:ty, $vals:expr, $h:expr, $w:expr, $ksize:expr, $iters:expr, $kind:expr) => {{
        let data: Vec<$T> = $vals.iter().map(|&v| v as $T).collect();
        let buf = ViewBuffer::from_vec_with_shape(data.clone(), vec![$h, $w]);
        let got = run_footprint(buf, $ksize, $iters, $kind, Footprint::Disk);
        let want = naive_disk_reference(&data, $h, $w, $ksize, $iters, $kind);
        assert_eq!(
            got.as_slice::<$T>(),
            &want[..],
            "disk: {} {}x{} ksize={} iters={}",
            stringify!($T),
            $h,
            $w,
            $ksize,
            $iters
        );
    }};
}

#[test]
fn disk_matches_naive_reference_all_dtypes() {
    let sizes: &[(usize, usize)] = &[(1, 1), (2, 3), (5, 5), (7, 19), (33, 21)];
    for &(h, w) in sizes {
        let vals = seeded_values(h * w, (h * 31 + w) as u64);
        for ksize in [1u32, 2, 3, 5, 7, 9, 15] {
            for iters in [0u32, 1, 2, 3] {
                for kind in [Kind::Min, Kind::Max] {
                    check_disk!(u8, vals, h, w, ksize, iters, kind);
                    check_disk!(u16, vals, h, w, ksize, iters, kind);
                    check_disk!(i32, vals, h, w, ksize, iters, kind);
                    check_disk!(f32, vals, h, w, ksize, iters, kind);
                    check_disk!(f64, vals, h, w, ksize, iters, kind);
                }
            }
        }
    }
}

#[test]
fn disk_is_the_extreme_over_the_euclidean_set() {
    for (h, w) in [(1, 9), (9, 1), (16, 23), (40, 40)] {
        let data: Vec<u8> = seeded_values(h * w, 94).iter().map(|&v| v as u8).collect();
        for ksize in [3u32, 5, 9, 13, 21] {
            for kind in [Kind::Min, Kind::Max] {
                let buf = ViewBuffer::from_vec_with_shape(data.clone(), vec![h, w]);
                let got = run_footprint(buf, ksize, 1, kind, Footprint::Disk);
                assert_eq!(
                    got.as_slice::<u8>(),
                    &brute_disk(&data, h, w, i64::from(ksize / 2), kind)[..],
                    "{h}x{w} ksize={ksize}"
                );
            }
        }
    }
}

#[test]
fn disk_keeps_nans_and_signed_zeros_bit_for_bit() {
    let (h, w) = (14, 17);
    let data: Vec<f64> = seeded_values(h * w, 12)
        .iter()
        .enumerate()
        .map(|(i, &v)| match (i % 29 == 0, v % 4) {
            (true, _) => f64::NAN,
            (_, 0) => 0.0,
            (_, 1) => -0.0,
            (_, 2) => v as f64,
            _ => -(v as f64),
        })
        .collect();
    for (ksize, iters) in [(3u32, 1u32), (5, 2), (7, 1), (9, 3)] {
        for kind in [Kind::Min, Kind::Max] {
            let buf = ViewBuffer::from_vec_with_shape(data.clone(), vec![h, w]);
            let got = run_footprint(buf, ksize, iters, kind, Footprint::Disk);
            let want = naive_disk_reference(&data, h, w, ksize, iters, kind);
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(got.as_slice::<f64>()),
                bits(&want),
                "ksize={ksize} iters={iters}"
            );
        }
    }
}

/// An image with no rows or no columns keeps its shape (the parity suite
/// found the incremental spans panicking on a zero width).
#[test]
fn disk_on_an_empty_image_keeps_its_shape() {
    for (h, w) in [(5, 0), (0, 4), (0, 0)] {
        for kind in [Kind::Min, Kind::Max] {
            let buf = ViewBuffer::from_vec_with_shape(Vec::<u8>::new(), vec![h, w]);
            let got = run_footprint(buf, 5, 2, kind, Footprint::Disk);
            assert_eq!(got.shape(), &[h, w]);
        }
    }
}

/// The fold order decides which of two equal zeros survives, so it is pinned
/// where it matters: zeros of both signs are the extreme (against a 1.0
/// background for a min, -1.0 for a max) and the centre pixel, which seeds
/// the fold and wins every tie, often is not one. The test above rarely
/// makes a zero the extreme, so it let a reversed lower half pass.
#[test]
fn disk_fold_order_decides_which_zero_survives() {
    let (h, w) = (19, 23);
    for kind in [Kind::Min, Kind::Max] {
        let away = if kind == Kind::Min { 1.0 } else { -1.0 };
        let data: Vec<f64> = seeded_values(h * w, 31)
            .iter()
            .map(|&v| match v % 5 {
                0 => 0.0,
                1 => -0.0,
                _ => away,
            })
            .collect();
        for (ksize, iters) in [(3u32, 1u32), (5, 1), (7, 2), (11, 1), (15, 1)] {
            let buf = ViewBuffer::from_vec_with_shape(data.clone(), vec![h, w]);
            let got = run_footprint(buf, ksize, iters, kind, Footprint::Disk);
            let want = naive_disk_reference(&data, h, w, ksize, iters, kind);
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(got.as_slice::<f64>()),
                bits(&want),
                "ksize={ksize} iters={iters}"
            );
        }
    }
}

/// Iterations are disk passes: two radius-2 disks reach (3, 2), which one
/// radius-4 disk also does, but not (4, 1)... whichever pixel differs, the
/// two are not the same operation, and a single wide pass would be wrong.
#[test]
fn disk_iterations_are_passes_not_one_wider_disk() {
    let (h, w) = (21, 21);
    let mut data = vec![0u8; h * w];
    data[10 * w + 10] = 255;
    let twice = run_footprint(
        ViewBuffer::from_vec_with_shape(data.clone(), vec![h, w]),
        5,
        2,
        Kind::Max,
        Footprint::Disk,
    );
    let once_wide = run_footprint(
        ViewBuffer::from_vec_with_shape(data, vec![h, w]),
        9,
        1,
        Kind::Max,
        Footprint::Disk,
    );
    assert_ne!(twice.as_slice::<u8>(), once_wide.as_slice::<u8>());
}

/// Every image from 1x1 to 70 wide or high, so each remainder of the row
/// loops, each block remainder of the column pass and each image smaller than
/// its window is met.
#[test]
fn every_small_size_matches_the_reference() {
    for size in 1usize..=70 {
        for (h, w) in [(size, 1 + size * 7 % 23), (1 + size * 5 % 19, size)] {
            let vals = seeded_values(h * w, (h * 71 + w) as u64);
            let bytes: Vec<u8> = vals.iter().map(|&v| v as u8).collect();
            let floats = awkward_floats(h * w, (h * 73 + w) as u64);
            for ksize in [3u32, 5, 7, 15, 31] {
                for kind in [Kind::Min, Kind::Max] {
                    for footprint in [Footprint::Square, Footprint::Disk] {
                        check_bits(&bytes, [h, w, 1], ksize, 1, kind, footprint);
                        check_bits(&floats, [h, w, 1], ksize, 1, kind, footprint);
                    }
                }
            }
        }
    }
}

/// One size as users have it, past every scratch buffer's first use.
#[test]
fn a_real_size_matches_the_reference() {
    let (h, w) = (240, 320);
    let vals = seeded_values(h * w * 3, 5);
    let bytes: Vec<u8> = vals.iter().map(|&v| v as u8).collect();
    let floats: Vec<f32> = vals.iter().map(|&v| v as f32 * 0.37 - 20.0).collect();
    for (ksize, iterations) in [(3u32, 1u32), (15, 1), (5, 3)] {
        for footprint in [Footprint::Square, Footprint::Disk] {
            check_bits(&bytes, [h, w, 3], ksize, iterations, Kind::Max, footprint);
            check_bits(&floats, [h, w, 3], ksize, iterations, Kind::Min, footprint);
        }
    }
}

/// A multi-channel image is its planes, each filtered on its own: no value
/// crosses into another channel, whatever the count, dtype, footprint or
/// number of iterations. Alpha is one more plane.
#[test]
fn each_channel_is_filtered_on_its_own() {
    for c in 1usize..=5 {
        for (h, w) in [(1, 1), (1, 9), (9, 1), (6, 5), (17, 23), (33, 40)] {
            let n = h * w * c;
            let vals = seeded_values(n, (n * 3 + c) as u64);
            let floats = awkward_floats(n, (n * 5 + c) as u64);
            macro_rules! typed {
                ($from:expr, $($t:ty),+) => {
                    ($($from.iter().map(|&v| v as $t).collect::<Vec<$t>>(),)+)
                };
            }
            let (u8s, u16s, i8s, i64s) = typed!(vals, u8, u16, i8, i64);
            let (f32s, f64s) = typed!(floats, f32, f64);
            for (ksize, iterations) in [(3u32, 1u32), (3, 3), (5, 2), (9, 1), (15, 1)] {
                for kind in [Kind::Min, Kind::Max] {
                    for footprint in [Footprint::Square, Footprint::Disk] {
                        macro_rules! check {
                            ($($data:ident),+) => {$(
                                check_bits(&$data, [h, w, c], ksize, iterations, kind, footprint);
                            )+};
                        }
                        check!(u8s, u16s, i8s, i64s, f32s, f64s);
                    }
                }
            }
        }
    }
}

/// The gradient of a multi-channel image is each channel's dilate minus its
/// erode, saturating at the dtype's maximum; a NaN stays one.
#[test]
fn the_gradient_is_dilate_minus_erode_per_channel() {
    fn check<T: ViewType + Default + PartialOrd>(
        data: Vec<T>,
        shape: [usize; 3],
        difference: impl Fn(T, T) -> T,
    ) {
        for footprint in [Footprint::Square, Footprint::Disk] {
            for ksize in [1u32, 3, 7] {
                let [hi, lo] = [Kind::Max, Kind::Min]
                    .map(|kind| reference(&data, shape, ksize, 1, kind, footprint));
                let want: Vec<T> = hi
                    .iter()
                    .zip(&lo)
                    .map(|(&a, &b)| difference(a, b))
                    .collect();
                let buf = |v: Vec<T>| ViewBuffer::from_vec_with_shape(v, shape.to_vec());
                let got = ViewExpr::new_source(buf(data.clone()))
                    .morph_gradient(ksize, footprint)
                    .plan()
                    .execute();
                assert!(
                    got.to_blob() == buf(want).to_blob(),
                    "{:?} {shape:?} {footprint:?} ksize={ksize}",
                    T::DTYPE
                );
            }
        }
    }
    for c in [1usize, 2, 3, 4] {
        let shape = [19, 22, c];
        let n = 19 * 22 * c;
        let vals = seeded_values(n, 40 + c as u64);
        check(
            vals.iter().map(|&v| v as u8).collect(),
            shape,
            |a: u8, b| a - b,
        );
        check(
            vals.iter().map(|&v| v as i8).collect(),
            shape,
            |a: i8, b| a.saturating_sub(b),
        );
        // A max is never below its min, so there is nothing to clamp.
        check(awkward_floats(n, 50 + c as u64), shape, |a: f64, b| a - b);
    }
}

/// The contract takes what the kernel takes: any channel count, rank 2 or 3.
#[test]
fn any_channel_count_passes_validation() {
    let ops = |ksize, footprint| {
        [
            ImageOpKind::Erode {
                ksize,
                iterations: 2,
                footprint,
            },
            ImageOpKind::Dilate {
                ksize,
                iterations: 1,
                footprint,
            },
            ImageOpKind::MorphGradient { ksize, footprint },
        ]
    };
    for shape in [&[9, 8][..], &[9, 8, 1], &[9, 8, 2], &[9, 8, 3], &[9, 8, 7]] {
        let data: Vec<u8> = vec![7; shape.iter().product()];
        let source = ViewExpr::new_source(ViewBuffer::from_vec_with_shape(data, shape.to_vec()));
        for footprint in [Footprint::Square, Footprint::Disk] {
            for kind in ops(5, footprint) {
                let op = ViewDto::Image(ImageOp { kind });
                let out = source.try_apply_op(op).expect("accepted").plan().execute();
                assert_eq!(out.shape(), shape);
            }
        }
    }
}

/// A disk past the image's edges, all of it from some: the edge rows and
/// pixels it repeats are folded once, to the reference's bits.
#[test]
fn a_disk_larger_than_the_image() {
    for shape in [[1, 1, 1], [1, 9, 1], [9, 1, 2], [3, 4, 2], [10, 10, 1]] {
        let n = shape.iter().product();
        for ksize in [5, 9, 21, 101] {
            for kind in [Kind::Min, Kind::Max] {
                for seed in 0..6 {
                    let floats = awkward_floats(n, seed);
                    check_bits(&floats, shape, ksize, 1, kind, Footprint::Disk);
                    let bytes: Vec<u8> = seeded_values(n, seed).iter().map(|&v| v as u8).collect();
                    check_bits(&bytes, shape, ksize, 2, kind, Footprint::Disk);
                }
            }
        }
    }
}
