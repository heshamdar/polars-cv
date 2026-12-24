//! Moving a view's packed units, a row or a plane at a time: **the leaf
//! copies [`Walk`](crate::core::strided::Walk) is made of.**
//!
//! A unit is a few packed bytes: an element, or a pixel's channels. The walk
//! says where a view's units lie; this module packs them:
//!
//! - [`copy_row`]: one row of evenly spaced units (a flipped row, a channel
//!   of an interleaved one);
//! - [`copy_plane`]: a grid of units whose rows and columns are both strided
//!   (a transpose, a rotation, pixels split into channel planes and planes
//!   joined into pixels).
//!
//! The rows, the splits and the joins are plain loops that move a unit member
//! by member, as the `u8` to `u64` its size is made of, at a stride that is a
//! constant where the loop is compiled: that is the shape LLVM vectorises (as
//! `ld3`/`st3` and a reversal on aarch64, as `pshufb` and permutes under
//! AVX2). Copying the unit as one `[u8; 3]` leaves the same loop scalar, 6x
//! slower for a flipped RGB row. A transpose is made of square blocks turned
//! in registers ([`Block`]), visited so that few cache lines are live at once.

use std::mem::size_of;
use std::ops::Range;

/// Copy `n` units of `unit` bytes, `step` bytes apart from `src` (any sign),
/// packed to `dst`.
///
/// # Safety
/// The units must be readable and `dst` writable for `n * unit` bytes, not
/// overlapping them.
#[inline(always)]
pub(crate) unsafe fn copy_row(src: *const u8, dst: *mut u8, n: usize, step: isize, unit: usize) {
    // SAFETY: every arm copies the same `n` units of `unit` bytes under the
    // caller's contract, as members whose sizes add up to `unit`.
    unsafe {
        match unit {
            1 => copy_members::<u8, 1>(src, dst, n, step),
            2 => copy_members::<u16, 1>(src, dst, n, step),
            3 => copy_members::<u8, 3>(src, dst, n, step),
            4 => copy_members::<u32, 1>(src, dst, n, step),
            6 => copy_members::<u16, 3>(src, dst, n, step),
            8 => copy_members::<u64, 1>(src, dst, n, step),
            12 => copy_members::<u32, 3>(src, dst, n, step),
            16 => copy_members::<u64, 2>(src, dst, n, step),
            _ => copy_runs(src, dst, n, step, unit),
        }
    }
}

/// [`copy_row`] for units of `elems` elements of `T`, for a kernel generic in
/// its dtype: it is compiled for the units an image has (one to four
/// channels), not for every size in bytes, which a kernel instance per dtype
/// and op would each carry a copy of.
///
/// # Safety
/// As [`copy_row`], with `elems * size_of::<T>()` for `unit`.
#[inline(always)]
pub(crate) unsafe fn copy_row_of<T>(
    src: *const u8,
    dst: *mut u8,
    n: usize,
    step: isize,
    elems: usize,
) {
    let elem = size_of::<T>();
    // SAFETY: the caller's contract, passed on.
    unsafe {
        match elems {
            1 => copy_row(src, dst, n, step, elem),
            2 => copy_row(src, dst, n, step, 2 * elem),
            3 => copy_row(src, dst, n, step, 3 * elem),
            4 => copy_row(src, dst, n, step, 4 * elem),
            _ => copy_runs(src, dst, n, step, elems * elem),
        }
    }
}

/// [`copy_row`] for units of any size, one `memcpy` each.
///
/// # Safety
/// As [`copy_row`].
#[inline(always)]
unsafe fn copy_runs(src: *const u8, dst: *mut u8, n: usize, step: isize, unit: usize) {
    for k in 0..n {
        let from = src.wrapping_offset(k as isize * step);
        // SAFETY: the caller's contract, unit by unit.
        unsafe { std::ptr::copy_nonoverlapping(from, dst.add(k * unit), unit) };
    }
}

/// [`copy_row`] for units of `C` members of `T`: a `memcpy` when they are
/// adjacent, else a loop for each spacing an image has (a flipped row; one
/// channel of 3 or 4), else a whole unit at a time: at a spacing known only at
/// run time nothing vectorises, and member by member costs a load and a store
/// more for every RGB pixel (a transposed row gathered 10-15% slower).
///
/// # Safety
/// As [`copy_row`], `unit` being `C * size_of::<T>()`.
#[inline(always)]
unsafe fn copy_members<T: Copy, const C: usize>(
    src: *const u8,
    dst: *mut u8,
    n: usize,
    step: isize,
) {
    let member = size_of::<T>() as isize;
    let unit = C as isize * member;
    // SAFETY: the caller's contract, passed on; adjacent units are one run.
    unsafe {
        if step == unit {
            std::ptr::copy_nonoverlapping(src, dst, n * C * size_of::<T>());
        } else if step == -unit {
            copy_spaced::<T, C>(src, dst, n, -unit);
        } else if C == 1 && step == 3 * member {
            copy_spaced::<T, C>(src, dst, n, 3 * member);
        } else if C == 1 && step == 4 * member {
            copy_spaced::<T, C>(src, dst, n, 4 * member);
        } else {
            copy_runs(src, dst, n, step, C * size_of::<T>());
        }
    }
}

/// The loop of [`copy_members`], compiled for each constant `step` it is
/// called with.
///
/// The members are written out, not looped over: where the destination is
/// known not to overlap the source (a scratch on the stack), LLVM takes that
/// inner loop for a `memcpy` of 3 bytes and the row stays scalar (6x slower
/// for a flipped RGB row).
///
/// # Safety
/// As [`copy_members`].
#[inline(always)]
unsafe fn copy_spaced<T: Copy, const C: usize>(
    src: *const u8,
    dst: *mut u8,
    n: usize,
    step: isize,
) {
    const { assert!(C <= 3, "a unit has at most 3 members") };
    let dst = dst.cast::<T>();
    for k in 0..n {
        let unit = src.wrapping_offset(k as isize * step).cast::<T>();
        let copy_member = |c: usize| {
            if c < C {
                // SAFETY: member `c` of unit `k`, read and written unaligned,
                // inside what the caller's contract covers.
                unsafe {
                    dst.add(k * C + c)
                        .write_unaligned(unit.wrapping_add(c).read_unaligned())
                };
            }
        };
        copy_member(0);
        copy_member(1);
        copy_member(2);
    }
}

/// A grid of `rows` x `cols` units to pack: the unit at row `r`, column `c`
/// is read `r * src_row + c * src_col` bytes from the source and written
/// `r * dst_row + c * unit` bytes from the destination.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Plane {
    /// Bytes per unit.
    pub(crate) unit: usize,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    /// Bytes from a source unit to the one a row down (any sign).
    pub(crate) src_row: isize,
    /// Bytes from a source unit to the one a column along (any sign).
    pub(crate) src_col: isize,
    /// Bytes from a destination row to the next (any sign).
    pub(crate) dst_row: isize,
}

/// Copy the units of `plane` from `src` to `dst`.
///
/// For a grid that is read across its rows: one whose rows are closer
/// together in the source (`src_row`) than its columns (`src_col`).
///
/// # Safety
/// Every unit of the grid must be readable from `src` and writable at `dst`,
/// and the two must not overlap.
#[inline(always)]
pub(crate) unsafe fn copy_plane(mut src: *const u8, mut dst: *mut u8, mut plane: Plane) {
    if plane.src_row < 0 {
        // Rows that run backwards in the source, taken from the last one.
        let last = plane.rows as isize - 1;
        src = src.wrapping_offset(last * plane.src_row);
        dst = dst.wrapping_offset(last * plane.dst_row);
        plane.src_row = -plane.src_row;
        plane.dst_row = -plane.dst_row;
    }
    let Plane {
        unit,
        rows,
        cols,
        src_row,
        src_col,
        dst_row,
    } = plane;
    let adjacent = src_row == unit as isize;
    macro_rules! by_channels {
        ($move:ident, $channels:expr, $($args:expr),+) => {
            match ($channels, unit) {
                (2, 1) => return $move::<u8, 2>($($args),+),
                (2, 2) => return $move::<u16, 2>($($args),+),
                (2, 4) => return $move::<u32, 2>($($args),+),
                (2, 8) => return $move::<u64, 2>($($args),+),
                (3, 1) => return $move::<u8, 3>($($args),+),
                (3, 2) => return $move::<u16, 3>($($args),+),
                (3, 4) => return $move::<u32, 3>($($args),+),
                (3, 8) => return $move::<u64, 3>($($args),+),
                (4, 1) => return $move::<u8, 4>($($args),+),
                (4, 2) => return $move::<u16, 4>($($args),+),
                (4, 4) => return $move::<u32, 4>($($args),+),
                (4, 8) => return $move::<u64, 4>($($args),+),
                _ => {}
            }
        };
    }
    // SAFETY: each arm copies the grid's own units, from and to the places
    // the caller's contract covers. A split is taken only of packed pixels
    // (a row down is the next member, a column along the next pixel), a join
    // only into them, and a `Turned` or spilling block only when the units of
    // a source column are adjacent.
    unsafe {
        if adjacent && src_col.unsigned_abs() == rows * unit {
            by_channels!(split, rows, src, dst, cols, src_col > 0, dst_row);
        }
        if adjacent && dst_row == (cols * unit) as isize {
            by_channels!(join, cols, src, dst, rows, src_col);
        }
        match (unit, adjacent) {
            (1, true) => transpose(Turned::<1, 16>, src, dst, plane),
            (2, true) => transpose(Turned::<2, 8>, src, dst, plane),
            (3, true) => transpose(Copied::spilling(3, 4), src, dst, plane),
            (4, true) => transpose(Turned::<4, 4>, src, dst, plane),
            (6, true) => transpose(Copied::spilling(6, 8), src, dst, plane),
            (8, true) => transpose(Turned::<8, 2>, src, dst, plane),
            (12, true) => transpose(Copied::spilling(12, 16), src, dst, plane),
            (1, false) => transpose(Copied::exactly(1), src, dst, plane),
            (2, false) => transpose(Copied::exactly(2), src, dst, plane),
            (3, false) => transpose(Copied::exactly(3), src, dst, plane),
            (4, false) => transpose(Copied::exactly(4), src, dst, plane),
            (6, false) => transpose(Copied::exactly(6), src, dst, plane),
            (8, false) => transpose(Copied::exactly(8), src, dst, plane),
            (12, false) => transpose(Copied::exactly(12), src, dst, plane),
            (16, _) => transpose(Copied::exactly(16), src, dst, plane),
            _ => transpose(Copied::exactly(unit), src, dst, plane),
        }
    }
}

/// Split `n` packed pixels of `C` `T`s into `C` rows of `T`s, `dst_row` bytes
/// apart; the pixels lie one after another from `src`, or one before another.
///
/// # Safety
/// The pixels must be readable and the rows writable, not overlapping them.
#[inline(always)]
unsafe fn split<T: Copy, const C: usize>(
    src: *const u8,
    dst: *mut u8,
    n: usize,
    forward: bool,
    dst_row: isize,
) {
    // SAFETY: the caller's contract; a loop per direction, so that the step
    // is a constant in each.
    unsafe {
        if forward {
            split_spaced::<T, C>(src, dst, n, C as isize, dst_row);
        } else {
            split_spaced::<T, C>(src, dst, n, -(C as isize), dst_row);
        }
    }
}

/// The loop of [`split`], the pixels `step` `T`s apart.
///
/// # Safety
/// As [`split`].
#[inline(always)]
unsafe fn split_spaced<T: Copy, const C: usize>(
    src: *const u8,
    dst: *mut u8,
    n: usize,
    step: isize,
    dst_row: isize,
) {
    let src = src.cast::<T>();
    for k in 0..n {
        let pixel = src.wrapping_offset(k as isize * step);
        for c in 0..C {
            let row = dst.wrapping_offset(c as isize * dst_row).cast::<T>();
            // SAFETY: member `c` of pixel `k`, and element `k` of row `c`.
            unsafe {
                row.add(k)
                    .write_unaligned(pixel.wrapping_add(c).read_unaligned())
            };
        }
    }
}

/// Join `C` planes of `n` `T`s, `src_plane` bytes apart, into `n` packed
/// pixels: the inverse of [`split`].
///
/// # Safety
/// The planes must be readable and the pixels writable, not overlapping them.
#[inline(always)]
unsafe fn join<T: Copy, const C: usize>(src: *const u8, dst: *mut u8, n: usize, src_plane: isize) {
    let dst = dst.cast::<T>();
    for k in 0..n {
        for c in 0..C {
            let plane = src.wrapping_offset(c as isize * src_plane).cast::<T>();
            // SAFETY: element `k` of plane `c`, and member `c` of pixel `k`.
            unsafe {
                dst.add(k * C + c)
                    .write_unaligned(plane.wrapping_add(k).read_unaligned())
            };
        }
    }
}

/// Rows and columns [`transpose`] finishes before it moves on, so that the
/// pages and cache lines of one tile are few whatever the image's size.
const TILE_ROWS: usize = 128;
const TILE_COLS: usize = 64;

/// The source and the destination of a [`transpose`].
#[derive(Clone, Copy)]
struct Grid {
    src: *const u8,
    dst: *mut u8,
    plane: Plane,
}

impl Grid {
    /// Where the unit at row `r`, column `c` is read and written.
    #[inline(always)]
    fn at(&self, r: usize, c: usize, unit: usize) -> (*const u8, *mut u8) {
        let (r, c) = (r as isize, c as isize);
        let p = &self.plane;
        (
            self.src.wrapping_offset(r * p.src_row + c * p.src_col),
            self.dst.wrapping_offset(r * p.dst_row + c * unit as isize),
        )
    }

    /// Copy the units of `rows` x `cols` one at a time.
    ///
    /// # Safety
    /// They are units of the grid, valid as [`copy_plane`] requires.
    #[inline(always)]
    unsafe fn copy_units(&self, rows: Range<usize>, cols: Range<usize>, unit: usize) {
        for r in rows {
            for c in cols.clone() {
                let (from, to) = self.at(r, c, unit);
                // SAFETY: a unit of the grid, the caller's contract.
                unsafe { std::ptr::copy_nonoverlapping(from, to, unit) };
            }
        }
    }
}

/// Copy `plane` in blocks: tile by tile, a tile in strips of a few
/// destination rows, a strip in square blocks along it.
///
/// A destination row is a source column, so each block touches as many cache
/// lines of both as it has units a side. In an image whose rows are a power
/// of two of bytes apart those lines share a few cache sets: a strip is no
/// taller than the ways of a set hold (8 rows; 16 of the small units, whose
/// blocks are that tall), and its lines are full before the next one starts.
///
/// # Safety
/// As [`copy_plane`]; when the block spills or turns whole rows, the units of
/// a source column must be adjacent (`plane.src_row == unit`).
#[inline(always)]
unsafe fn transpose<B: Block>(block: B, src: *const u8, dst: *mut u8, plane: Plane) {
    let grid = Grid { src, dst, plane };
    let (rows, cols, unit) = (plane.rows, plane.cols, block.unit());
    let strip = if unit < 4 { 16 } else { 8 };
    // A block that spills reads into the next unit of its source column and
    // writes into the next of its destination row, which is written after
    // it: the grid's last row and column have no next.
    let spill = usize::from(block.spills());
    let (inner_rows, inner_cols) = (rows - spill, cols - spill);
    for tile_row in (0..rows).step_by(TILE_ROWS) {
        let tile_end = (tile_row + TILE_ROWS).min(rows);
        for c0 in (0..cols).step_by(TILE_COLS) {
            let c1 = (c0 + TILE_COLS).min(cols);
            for r0 in (tile_row..tile_end).step_by(strip) {
                let r1 = (r0 + strip).min(tile_end);
                let block_rows = r0 + (r1.min(inner_rows) - r0) / B::SIDE * B::SIDE;
                let block_cols = c0 + (c1.min(inner_cols) - c0) / B::SIDE * B::SIDE;
                for c in (c0..block_cols).step_by(B::SIDE) {
                    for r in (r0..block_rows).step_by(B::SIDE) {
                        let (from, to) = grid.at(r, c, unit);
                        // SAFETY: a block of the grid, with its spill.
                        unsafe { block.copy(from, to, &plane) };
                    }
                }
                // SAFETY: the units of the grid the blocks left, right of
                // them and below them; after the blocks, whose spill they
                // overwrite.
                unsafe {
                    grid.copy_units(r0..block_rows, block_cols..c1, unit);
                    grid.copy_units(block_rows..r1, c0..c1, unit);
                }
            }
        }
    }
}

/// How [`transpose`] copies a block of `SIDE` x `SIDE` units.
trait Block: Copy {
    const SIDE: usize;

    /// Bytes per unit.
    fn unit(self) -> usize;

    /// Whether a unit is moved with bytes of the next one.
    fn spills(self) -> bool;

    /// Copy the block whose first unit is at `src` and goes to `dst`.
    ///
    /// # Safety
    /// The block's units, and one more a side when it spills, are units of
    /// `plane`, valid as [`transpose`] requires.
    unsafe fn copy(self, src: *const u8, dst: *mut u8, plane: &Plane);
}

/// A block copied unit by unit, `moved` bytes for each: a 3-byte unit moved
/// as 4 bytes is one load and one store instead of two of each, the extra
/// byte overwritten by the next unit of the row. Built with literals, so each
/// copy is of a constant size.
#[derive(Clone, Copy)]
struct Copied {
    unit: usize,
    moved: usize,
}

impl Copied {
    #[inline(always)]
    fn exactly(unit: usize) -> Self {
        Copied { unit, moved: unit }
    }

    #[inline(always)]
    fn spilling(unit: usize, moved: usize) -> Self {
        Copied { unit, moved }
    }
}

impl Block for Copied {
    const SIDE: usize = 4;

    #[inline(always)]
    fn unit(self) -> usize {
        self.unit
    }

    #[inline(always)]
    fn spills(self) -> bool {
        self.moved > self.unit
    }

    #[inline(always)]
    unsafe fn copy(self, src: *const u8, dst: *mut u8, plane: &Plane) {
        for r in 0..Self::SIDE {
            for c in 0..Self::SIDE {
                let from = r as isize * plane.src_row + c as isize * plane.src_col;
                let to = r as isize * plane.dst_row + (c * self.unit) as isize;
                // SAFETY: a unit of the block and, when it spills, bytes of
                // the next one a row down in the source and a column along
                // in the destination (the caller's contract), which is
                // written after it.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.wrapping_offset(from),
                        dst.wrapping_offset(to),
                        self.moved,
                    );
                }
            }
        }
    }
}

/// A block of `W` x `W` adjacent `N`-byte units (`N * W == 16`), turned in
/// registers: each source column's `W` units are one vector, and
/// [`transposed`] leaves a destination row in each.
#[derive(Clone, Copy)]
struct Turned<const N: usize, const W: usize>;

impl<const N: usize, const W: usize> Block for Turned<N, W> {
    const SIDE: usize = {
        assert!(N * W == size_of::<V16>());
        W
    };

    #[inline(always)]
    fn unit(self) -> usize {
        N
    }

    #[inline(always)]
    fn spills(self) -> bool {
        false
    }

    #[inline(always)]
    unsafe fn copy(self, src: *const u8, dst: *mut u8, plane: &Plane) {
        // SAFETY: the `W` adjacent units of source column `c` are the 16
        // bytes from it (the caller's contract).
        let column = |c: usize| unsafe {
            src.wrapping_offset(c as isize * plane.src_col)
                .cast::<V16>()
                .read_unaligned()
        };
        let rows = transposed::<N, W>(std::array::from_fn(column));
        for (r, row) in rows.into_iter().enumerate() {
            let to = dst.wrapping_offset(r as isize * plane.dst_row);
            // SAFETY: the `W` units of destination row `r` are the 16 bytes
            // from it (the caller's contract).
            unsafe { to.cast::<V16>().write_unaligned(row) };
        }
    }
}

/// The `W` x `W` block of `N`-byte units (`N * W == 16`) whose rows are `v`,
/// its rows and columns swapped, by `log2(W)` rounds of interleaving the first
/// half of the vectors with the second: each rotates the bits of a unit's
/// index by one.
#[inline(always)]
fn transposed<const N: usize, const W: usize>(mut v: [V16; W]) -> [V16; W] {
    for _ in 0..W.ilog2() {
        let halves = v;
        for i in 0..W / 2 {
            (v[2 * i], v[2 * i + 1]) = zip::<N>(halves[i], halves[i + W / 2]);
        }
    }
    v
}

/// The rows and columns of an 8 x 8 block of samples swapped, in registers.
#[inline(always)]
pub(crate) fn transpose_8x8(rows: [[i16; 8]; 8]) -> [[i16; 8]; 8] {
    // SAFETY: `[i16; 8]` and `V16` are both 16 bytes for which every bit
    // pattern is valid, and so are eight of them.
    unsafe {
        let rows = std::mem::transmute::<[[i16; 8]; 8], [V16; 8]>(rows);
        std::mem::transmute::<[V16; 8], [[i16; 8]; 8]>(transposed::<2, 8>(rows))
    }
}

/// Sixteen bytes in a register.
#[cfg(target_arch = "aarch64")]
type V16 = std::arch::aarch64::uint8x16_t;
#[cfg(target_arch = "x86_64")]
type V16 = std::arch::x86_64::__m128i;
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
type V16 = [u8; 16];

/// Interleave the `N`-byte units of `a` and `b`: the first 16 bytes of
/// `a0 b0 a1 b1 …`, and the last.
///
/// Intrinsics, because LLVM does not find these instructions in
/// [`zip_bytes`] on x86-64: a gray transpose built on it is 4x slower there.
/// Both are baseline instructions of their target (NEON, SSE2).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn zip<const N: usize>(a: V16, b: V16) -> (V16, V16) {
    use std::arch::aarch64::*;
    macro_rules! zip_as {
        ($from:ident, $to:ident, $lo:ident, $hi:ident) => {{
            let (a, b) = ($from(a), $from(b));
            ($to($lo(a, b)), $to($hi(a, b)))
        }};
    }
    // SAFETY: NEON, which these need, is part of every aarch64 target's
    // baseline.
    unsafe {
        match N {
            1 => (vzip1q_u8(a, b), vzip2q_u8(a, b)),
            2 => zip_as!(
                vreinterpretq_u16_u8,
                vreinterpretq_u8_u16,
                vzip1q_u16,
                vzip2q_u16
            ),
            4 => zip_as!(
                vreinterpretq_u32_u8,
                vreinterpretq_u8_u32,
                vzip1q_u32,
                vzip2q_u32
            ),
            8 => zip_as!(
                vreinterpretq_u64_u8,
                vreinterpretq_u8_u64,
                vzip1q_u64,
                vzip2q_u64
            ),
            _ => unreachable!("a vector is zipped in units of 1, 2, 4 or 8 bytes"),
        }
    }
}

/// Interleave the `N`-byte units of `a` and `b`; see the aarch64 build.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn zip<const N: usize>(a: V16, b: V16) -> (V16, V16) {
    use std::arch::x86_64::*;
    // SAFETY: SSE2, which these need, is part of every x86-64 target's
    // baseline.
    unsafe {
        match N {
            1 => (_mm_unpacklo_epi8(a, b), _mm_unpackhi_epi8(a, b)),
            2 => (_mm_unpacklo_epi16(a, b), _mm_unpackhi_epi16(a, b)),
            4 => (_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b)),
            8 => (_mm_unpacklo_epi64(a, b), _mm_unpackhi_epi64(a, b)),
            _ => unreachable!("a vector is zipped in units of 1, 2, 4 or 8 bytes"),
        }
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
use zip_bytes as zip;

/// `zip` in portable code: what a target without one of its own runs, and
/// what the intrinsics are tested against.
#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
#[inline(always)]
fn zip_bytes<const N: usize>(a: [u8; 16], b: [u8; 16]) -> ([u8; 16], [u8; 16]) {
    let from = |at: usize| {
        let (unit, byte) = (at / N, at % N);
        let source = if unit.is_multiple_of(2) { a } else { b };
        source[unit / 2 * N + byte]
    };
    (
        std::array::from_fn(from),
        std::array::from_fn(|at| from(16 + at)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The target's interleaving instructions are the portable `zip_bytes`,
    /// for every unit a block is turned in.
    #[test]
    fn zip_interleaves_as_the_portable_build() {
        fn check<const N: usize>() {
            let a: [u8; 16] = std::array::from_fn(|i| i as u8);
            let b: [u8; 16] = std::array::from_fn(|i| 100 + i as u8);
            // SAFETY: a vector register and 16 bytes hold the same plain data.
            let vector = |bytes| unsafe { std::mem::transmute::<[u8; 16], V16>(bytes) };
            // SAFETY: as above.
            let bytes = |vector| unsafe { std::mem::transmute::<V16, [u8; 16]>(vector) };
            let (lo, hi) = zip::<N>(vector(a), vector(b));
            let got = (bytes(lo), bytes(hi));
            assert_eq!(got, zip_bytes::<N>(a, b), "{N}-byte units");
        }
        check::<1>();
        check::<2>();
        check::<4>();
        check::<8>();
        let (lo, _) = zip_bytes::<2>([1; 16], [2; 16]);
        assert_eq!(lo[..8], [1, 1, 2, 2, 1, 1, 2, 2]);
    }

    #[test]
    fn a_transpose_swaps_rows_and_columns() {
        let block: [[i16; 8]; 8] =
            std::array::from_fn(|r| std::array::from_fn(|c| (r * 8 + c) as i16 * 517));
        let transposed = transpose_8x8(block);
        for (r, row) in transposed.iter().enumerate() {
            for (c, &sample) in row.iter().enumerate() {
                assert_eq!(sample, block[c][r]);
            }
        }
    }
}
