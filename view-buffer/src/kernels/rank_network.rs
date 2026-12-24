//! Selection networks: a sliding window's order statistics as one circuit of
//! min/max steps, run over whole rows.
//!
//! A sorting network orders its values by a fixed sequence of
//! compare-exchanges, whatever the values are, so one runs on a vector as on
//! a scalar: every lane is a pixel. The cost of a window is then the steps
//! its pixels cannot share (Adams, "Fast median filters using separable
//! sorting networks", SIGGRAPH 2021). [`Circuit::new`] shares them two ways:
//!
//! - **along a row**: a block of the window is sorted once per pixel, and
//!   the block twice as wide is the merge of it with itself, read further
//!   along the same row;
//! - **between rows**: a tile of output rows is selected together. The rows
//!   all of their windows hold are sorted once, whatever can no longer be a
//!   wanted order statistic is dropped, and each half of the tile merges in
//!   the rows that only it reads, down to single rows.
//!
//! Everything is built from one primitive, Batcher's odd-even merge, and a
//! step whose result nothing reads is left out, which is what makes a
//! selection of the last merges. Any window, any rank and any dtype (through
//! [`Ranked::Key`](crate::core::order::Ranked::Key)) is one more circuit, not
//! one more kernel.

use std::ops::Range;

use super::rank::{Image, Selected};
use super::reduction::PercentileAt;
use crate::core::dispatch::SimdKernel;

/// The most output rows selected together. Past this the rows only one half
/// reads outweigh what sharing saves, and the circuit takes longer to build.
const MAX_TILE: usize = 16;

/// Bytes of a register: the lanes one step computes before the next runs.
/// Long enough to hide the loop around a step, short enough that a 7 x 7
/// window's 44 registers take 36 KiB; 512 and 1024 run within 10% of it.
const REGISTER_BYTES: usize = 768;

const CACHE_LINE: usize = 64;

/// A step computes whole multiples of this many lanes, so its loop has no
/// scalar tail; the lanes past a row's end are never read.
const LANES: usize = 16;

/// A value of the circuit being built: what `id` holds, `col` pixels further
/// along. An `id` below the input row count is that row; compare `i` gives
/// the two after `inputs + 2 * i`, its minimum then its maximum.
#[derive(Clone, Copy)]
struct Value {
    id: u32,
    col: u32,
}

/// A sorted list of values.
type Sorted = Vec<Value>;

/// `values`, each read `cols` pixels further along.
fn along(values: &[Value], cols: usize) -> Sorted {
    let further = |v: &Value| Value {
        id: v.id,
        col: v.col + cols as u32,
    };
    values.iter().map(further).collect()
}

/// The part of a window sorted so far, less the values that can no longer be
/// a wanted order statistic.
#[derive(Clone)]
struct Partial {
    values: Sorted,
    /// The rank of the first wanted statistic among `values` and the
    /// `missing` ones.
    rank: usize,
    /// Values of the window not merged in yet.
    missing: usize,
}

struct Builder {
    height: usize,
    width: usize,
    inputs: usize,
    /// Order statistics wanted, from `Partial::rank` on: one, or two.
    wanted: usize,
    compares: Vec<[Value; 2]>,
}

impl Builder {
    /// The smaller and the larger of `a` and `b`.
    fn compare(&mut self, a: Value, b: Value) -> [Value; 2] {
        // Computed at the first pixel either is read from, and read back
        // from there: no lane is computed to the left of what is needed.
        let col = a.col.min(b.col);
        let id = (self.inputs + 2 * self.compares.len()) as u32;
        self.compares.push([a, b].map(|v| Value {
            col: v.col - col,
            ..v
        }));
        [Value { id, col }, Value { id: id + 1, col }]
    }

    /// The values of `a` and of `b`, each sorted and not empty, as one list:
    /// Batcher's odd-even merge.
    fn merge(&mut self, a: &[Value], b: &[Value]) -> Sorted {
        // Each side is padded to one power of two by values above any other
        // (`None`), whose compares are known and cost no step.
        let half = a.len().max(b.len()).next_power_of_two();
        let mut merged = vec![None; 2 * half];
        for (side, values) in merged.chunks_exact_mut(half).zip([a, b]) {
            for (to, &value) in side.iter_mut().zip(values) {
                *to = Some(value);
            }
        }
        let (mut gap, mut first) = (half, 0);
        while gap > 0 {
            for start in (first..2 * half - gap).step_by(2 * gap) {
                for i in start..start + gap {
                    match (merged[i], merged[i + gap]) {
                        (Some(a), Some(b)) => {
                            let [lo, hi] = self.compare(a, b);
                            (merged[i], merged[i + gap]) = (Some(lo), Some(hi));
                        }
                        (None, Some(_)) => merged.swap(i, i + gap),
                        (_, None) => {}
                    }
                }
            }
            gap /= 2;
            first = gap;
        }
        merged.into_iter().flatten().collect()
    }

    /// One pixel of each of the input rows `rows`, sorted.
    fn column(&mut self, rows: Range<usize>) -> Sorted {
        if rows.len() == 1 {
            let id = rows.start as u32;
            return vec![Value { id, col: 0 }];
        }
        let mid = rows.start + rows.len().div_ceil(2);
        let above = self.column(rows.start..mid);
        let below = self.column(mid..rows.end);
        self.merge(&above, &below)
    }

    /// The window's pixels of input rows `rows`, sorted: columns doubled in
    /// number while they fit the window, each time by a merge with the same
    /// block further along, and the widths that sum to the window's merged.
    fn block(&mut self, rows: Range<usize>) -> Sorted {
        let mut doubled = self.column(rows);
        let mut block: Option<Sorted> = None;
        let mut cols = 1;
        loop {
            if self.width & cols != 0 {
                block = Some(match block {
                    Some(narrower) => self.merge(&doubled, &along(&narrower, cols)),
                    None => doubled.clone(),
                });
            }
            if 2 * cols > self.width {
                return block.expect("a window is at least one pixel wide");
            }
            doubled = self.merge(&doubled, &along(&doubled, cols));
            cols *= 2;
        }
    }

    /// The sorted `values`, `missing` more of the window to come, less those
    /// that can no longer be a wanted order statistic.
    fn partial(&self, values: Sorted, rank: usize, missing: usize) -> Partial {
        // A missing value moves one of these up the order by one at most, so
        // a value more than `missing` below the first wanted rank stays
        // below it, and one past the last wanted rank stays past it.
        let from = rank.saturating_sub(missing);
        let to = values.len().min(rank + self.wanted);
        Partial {
            values: values[from..to].to_vec(),
            rank: rank - from,
            missing,
        }
    }

    /// `partial` with the window's pixels of input rows `rows` merged in.
    fn with_rows(&mut self, partial: &Partial, rows: Range<usize>) -> Partial {
        let more = self.block(rows);
        let merged = self.merge(&partial.values, &more);
        self.partial(merged, partial.rank, partial.missing - more.len())
    }

    /// Output rows `outs`' order statistics, appended to `found`; `partial`
    /// holds the input rows all of their windows read (output row `i` reads
    /// rows `i..i + height`).
    fn select(&mut self, outs: Range<usize>, partial: Partial, found: &mut Vec<Sorted>) {
        if outs.len() == 1 {
            found.push(partial.values);
            return;
        }
        let mid = outs.start + outs.len() / 2;
        let above = self.with_rows(&partial, mid - 1..outs.end - 1);
        self.select(outs.start..mid, above, found);
        let below = self.with_rows(&partial, outs.start + self.height..mid + self.height);
        self.select(mid..outs.end, below, found);
    }
}

/// Where a step reads: a slot (an input row, or past those a register), `col`
/// pixels along.
#[derive(Clone, Copy)]
struct Read {
    slot: usize,
    col: usize,
}

/// The registers a step writes: the smaller of its two values, the larger,
/// or both.
#[derive(Clone, Copy)]
enum Write {
    Min(usize),
    Max(usize),
    Both(usize, usize),
}

/// One min/max step.
struct Step {
    a: Read,
    b: Read,
    write: Write,
    /// How many pixels past a chunk's own lanes are read from the result.
    beyond: usize,
}

/// How many of an image's `rows` output rows are computed together under a
/// window of `height`.
fn tile(height: usize, rows: usize) -> usize {
    (1 << height.div_ceil(2).ilog2()).min(MAX_TILE).min(rows)
}

/// A window's order statistics as min/max steps over registers.
pub(super) struct Circuit {
    height: usize,
    width: usize,
    /// Output rows computed together, from `height + tile - 1` input rows.
    tile: usize,
    registers: usize,
    steps: Vec<Step>,
    /// Each output row's order statistic and, if wanted, the next.
    outputs: Vec<(Read, Option<Read>)>,
}

impl Circuit {
    /// The circuit for the `rank`-th order statistic (0-based) of a
    /// `height` x `width` window, and the one after it if `next`, over an
    /// image of `rows` rows.
    pub(super) fn new(height: usize, width: usize, rank: usize, next: bool, rows: usize) -> Self {
        let tile = tile(height, rows);
        let mut builder = Builder {
            height,
            width,
            inputs: height + tile - 1,
            wanted: 1 + usize::from(next),
            compares: Vec::new(),
        };
        let shared = builder.block(tile - 1..height);
        let missing = height * width - shared.len();
        let shared = builder.partial(shared, rank, missing);
        let mut found = Vec::with_capacity(tile);
        builder.select(0..tile, shared, &mut found);
        Self::compile(builder, tile, &found)
    }

    /// The steps `found` needs, each given registers.
    fn compile(builder: Builder, tile: usize, found: &[Sorted]) -> Self {
        let Builder {
            height,
            width,
            inputs,
            compares,
            ..
        } = builder;
        // Backwards from the outputs: how far along each value is read, if
        // it is read at all, and the last compare to read it.
        const NEVER: usize = usize::MAX;
        let mut beyond: Vec<Option<usize>> = vec![None; inputs + 2 * compares.len()];
        let mut last_read = vec![0; beyond.len()];
        for value in found.iter().flatten() {
            let (id, col) = (value.id as usize, value.col as usize);
            beyond[id] = beyond[id].max(Some(col));
            last_read[id] = NEVER;
        }
        for (i, pair) in compares.iter().enumerate().rev() {
            let id = inputs + 2 * i;
            let Some(reach) = beyond[id].max(beyond[id + 1]) else {
                continue;
            };
            for value in pair {
                let (id, col) = (value.id as usize, value.col as usize);
                beyond[id] = beyond[id].max(Some(reach + col));
                last_read[id] = last_read[id].max(i);
            }
        }

        // Forwards: a value takes a free register, and the ones read for the
        // last time are free after it (never for it: a step's reads and
        // writes are distinct registers).
        let mut slots: Vec<usize> = (0..beyond.len()).collect();
        let (mut free, mut registers) = (Vec::new(), 0);
        let mut steps = Vec::with_capacity(compares.len());
        for (i, &[a, b]) in compares.iter().enumerate() {
            let id = inputs + 2 * i;
            let Some(reach) = beyond[id].max(beyond[id + 1]) else {
                continue;
            };
            let mut take = |id: usize| {
                let register = free.pop().unwrap_or_else(|| {
                    registers += 1;
                    registers - 1
                });
                slots[id] = inputs + register;
                register
            };
            let write = match (beyond[id], beyond[id + 1]) {
                (_, None) => Write::Min(take(id)),
                (None, _) => Write::Max(take(id + 1)),
                (Some(_), Some(_)) => Write::Both(take(id), take(id + 1)),
            };
            let read = |v: Value| Read {
                slot: slots[v.id as usize],
                col: v.col as usize,
            };
            steps.push(Step {
                a: read(a),
                b: read(b),
                write,
                beyond: reach,
            });
            for id in [a.id as usize, b.id as usize] {
                if id >= inputs && last_read[id] == i {
                    free.push(slots[id] - inputs);
                    // Freed once, though both sides may read it.
                    last_read[id] = NEVER;
                }
            }
        }
        let read = |v: &Value| Read {
            slot: slots[v.id as usize],
            col: v.col as usize,
        };
        let circuit = Circuit {
            height,
            width,
            tile,
            registers,
            steps,
            outputs: found
                .iter()
                .map(|values| (read(&values[0]), values.get(1).map(read)))
                .collect(),
        };
        circuit.assert_sound();
        circuit
    }

    fn inputs(&self) -> usize {
        self.height + self.tile - 1
    }

    /// Panic unless every step reads slots that exist, no further along than
    /// a row is padded for, and writes registers that exist and that it does
    /// not read: what [`Select::run`]'s unchecked slices rely on.
    fn assert_sound(&self) {
        let inputs = self.inputs();
        for Step {
            a,
            b,
            write,
            beyond,
        } in &self.steps
        {
            for read in [a, b] {
                assert!(read.slot < inputs + self.registers);
                assert!(read.col + beyond < self.width);
            }
            let (first, second) = match *write {
                Write::Min(r) | Write::Max(r) => (r, None),
                Write::Both(lo, hi) => (lo, Some(hi)),
            };
            assert!(second != Some(first), "a step writes one register twice");
            for register in std::iter::once(first).chain(second) {
                assert!(register < self.registers);
                assert!(a.slot != inputs + register && b.slot != inputs + register);
            }
        }
    }
}

/// A [`Circuit`] run over an image: each pixel's percentile, row-major.
#[derive(Clone)]
pub(super) struct Select<'a, T> {
    pub(super) image: Image<'a, T>,
    pub(super) circuit: &'a Circuit,
    pub(super) at: PercentileAt,
}

/// The bytes [`Select`] takes for a `height` x `width` window over `image`,
/// within a few percent: about a register per pixel of the window, and the
/// rows it reaches.
pub(super) fn scratch_bytes<T>(image: &Image<'_, T>, height: usize, width: usize) -> usize {
    let bytes = |pixels: usize| (pixels * image.channels).saturating_mul(size_of::<T>());
    let registers = height
        .saturating_mul(width)
        .saturating_mul(REGISTER_BYTES + bytes(width));
    registers.saturating_add(height.saturating_mul(bytes(image.width + width)))
}

/// About how long the network of a `height` x `width` window takes over
/// `image`, building it included, in ns of an M4 core: a time to weigh the
/// other ways' against. Over 2,300 windows of up to 120 x 120, 1 x 301 and
/// 301 x 1 and images of up to 1080 x 1920, the way that is chosen by it is 1%
/// slower than the faster one on average, and never three times.
///
/// What decides is that a step is built in as long as it takes to run ten
/// times, and runs over a few lanes in as long as over a hundred: a small or a
/// narrow image makes little use of either. A wide window's steps compute
/// lanes past the row's end, too.
pub(super) fn time<T>(image: &Image<'_, T>, height: usize, width: usize) -> f64 {
    const BUILD: f64 = 25.0;
    const STEP: f64 = 2.5;
    const BYTE: f64 = 1.0 / 60.0;
    let bytes = |pixels: usize| (pixels * image.channels * size_of::<T>()) as f64;
    let (rows, row) = (image.rows.len(), bytes(image.width));
    let tile = tile(height, rows);
    let pixels = height as f64 * width as f64;
    // Fitted to the circuits themselves.
    let steps = 0.4 * pixels * (pixels.log2().floor() + 1.0) * f64::from(2 + tile.ilog2());
    let chunks = (row / REGISTER_BYTES as f64).ceil();
    let past_the_end = 0.2 * bytes(width);
    let a_tile = chunks * (STEP + BYTE * past_the_end) + BYTE * row;
    steps * (BUILD + rows.div_ceil(tile) as f64 * a_tile)
}

impl<T: Selected> SimdKernel for Select<'_, T> {
    type Output = Vec<T>;

    #[inline(always)]
    fn run(self) -> Vec<T> {
        let Select { image, circuit, at } = self;
        let (h, c) = (image.rows.len(), image.channels);
        let (inputs, pad) = (circuit.inputs(), (circuit.width - 1) * c);
        let lanes = image.width * c;
        let zero = T::default().key();
        // The rows a tile reads, padded either side, in a ring: padded row
        // `p` (image row `p - height / 2`) in place `p % inputs`.
        let row_len = lanes + pad + LANES;
        let mut ring = vec![zero; inputs * row_len];
        let mut loaded = 0;
        let block = REGISTER_BYTES / size_of::<T::Key>();
        // Every register starts a cache line: a vector stored across two
        // costs half as much again over the whole circuit.
        let line = CACHE_LINE / size_of::<T::Key>();
        let register_len = (block + pad + LANES).next_multiple_of(line);
        let mut registers = vec![zero; circuit.registers * register_len + line];
        let first = registers.as_ptr().align_offset(CACHE_LINE).min(line);
        // Where a chunk's lane 0 is in each slot.
        let mut slots: Vec<*const T::Key> = vec![std::ptr::null(); inputs + circuit.registers];
        let mut out = vec![T::default(); h * lanes];
        for y in (0..h).step_by(circuit.tile) {
            for p in loaded..y + inputs {
                image.padded_row(
                    p as isize - (circuit.height / 2) as isize,
                    circuit.width / 2,
                    &mut ring[p % inputs * row_len..][..row_len],
                );
            }
            loaded = y + inputs;
            for x in (0..lanes).step_by(block) {
                let n = block.min(lanes - x);
                let ring_at = |slot: usize| (y + slot) % inputs * row_len + x;
                let scratch = registers[first..].as_mut_ptr();
                for (slot, base) in slots.iter_mut().enumerate() {
                    *base = if slot < inputs {
                        ring[ring_at(slot)..].as_ptr()
                    } else {
                        scratch.wrapping_add((slot - inputs) * register_len)
                    };
                }
                for step in &circuit.steps {
                    let len = (n + step.beyond * c).next_multiple_of(LANES);
                    // SAFETY: `Circuit::assert_sound` held every slot below
                    // `slots.len()`, every register below `registers`, and
                    // `col + beyond` to `width - 1`, so a read ends at most
                    // `n + pad + LANES - 1` past its slot's lane 0. A
                    // register holds that many (`n <= block`), and so does
                    // the rest of a ring row from `x` (`x + n <= lanes`).
                    // It also held the registers a step writes distinct from
                    // each other and from the slots it reads, so the two
                    // exclusive slices overlap nothing. Every element is
                    // initialised, and `registers` is reached only through
                    // `scratch` until the steps are done.
                    unsafe {
                        let read = |read: Read| {
                            std::slice::from_raw_parts(slots[read.slot].add(read.col * c), len)
                        };
                        let write = |register: usize| {
                            std::slice::from_raw_parts_mut(
                                scratch.add(register * register_len),
                                len,
                            )
                        };
                        let (a, b) = (read(step.a), read(step.b));
                        match step.write {
                            Write::Min(lo) => map2(a, b, write(lo), |a, b| a.min(b)),
                            Write::Max(hi) => map2(a, b, write(hi), |a, b| a.max(b)),
                            Write::Both(lo, hi) => exchange(a, b, write(lo), write(hi)),
                        }
                    }
                }
                let found = |read: Read| {
                    let (from, at) = if read.slot < inputs {
                        (&ring, ring_at(read.slot))
                    } else {
                        (&registers, first + (read.slot - inputs) * register_len)
                    };
                    &from[at + read.col * c..][..n]
                };
                let rows = out.chunks_exact_mut(lanes).skip(y);
                for (&(low, high), row) in circuit.outputs.iter().zip(rows) {
                    T::percentiles(at, found(low), high.map(found), &mut row[x..][..n]);
                }
            }
        }
        out
    }
}

#[inline(always)]
fn map2<K: Copy>(a: &[K], b: &[K], out: &mut [K], f: impl Fn(K, K) -> K) {
    for ((&a, &b), out) in a.iter().zip(b).zip(out) {
        *out = f(a, b);
    }
}

#[inline(always)]
fn exchange<K: Copy + Ord>(a: &[K], b: &[K], lo: &mut [K], hi: &mut [K]) {
    for (((&a, &b), lo), hi) in a.iter().zip(b).zip(lo).zip(hi) {
        *lo = a.min(b);
        *hi = a.max(b);
    }
}
