//! A scan shared out between threads.
//!
//! What lanes do on one core, a level up: each thread has a stretch of the scan
//! to itself, which it decodes from a guess with lanes of its own. Afterwards
//! the end of each stretch is run on until it meets the next one's blocks.
//! Restart intervals are shared out whole, with nothing to guess.

use alloc::vec::Vec;
use core::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use super::{
    with_room, BlockTables, Blocks, Lane, Room, Scan, Source, Tables, Unsound, KEPT, LANES,
    MOST_BLOCKS, PADDING, SHARE, TAIL
};
use crate::team::Team;

/// Have `team` find `find(0)`, `find(1)`...: all `count` of them, or `None` if
/// one is `None`.
pub(crate) fn collect<T: Send>(
    team: &dyn Team, count: usize, find: impl Fn(usize) -> Option<T> + Sync
) -> Option<Vec<T>> {
    let found: Vec<_> = (0..count).map(|_| Mutex::new(None)).collect();
    team.run(count, &|at| {
        let one = find(at);
        if let Ok(mut found) = found[at].lock() {
            *found = one;
        }
    });
    found.into_iter().map(|found| found.into_inner().ok()?).collect()
}

/// Bytes of a scan that are worth waking a thread for: some 200 us of work.
const SMALLEST_STRETCH: usize = 48 << 10;
/// Stretches to a thread: they differ, and so do cores.
const TO_A_THREAD: usize = 3;

/// All the blocks of a scan.
pub(crate) struct Stored {
    runs: Vec<Run>,
    interval: usize,
    /// Pieces that work on them all is worth: a thread is not woken for less.
    pub(crate) pieces: usize
}

/// Blocks that follow one another.
struct Run {
    /// The number in the scan of the first one that counts.
    first: usize,
    /// Blocks before that one, decoded while the guess was not yet in step.
    skipped: usize,
    blocks: Vec<[i16; 64]>
}

/// Blocks decoded from a guess on. There are none if it never fell into step.
#[derive(Default)]
struct Stretch {
    blocks: Vec<[i16; 64]>,
    /// How many at the start are damaged, and so wrong.
    wrong: usize,
    /// The bits the first ones start at, and the one the last ends at.
    starts: Vec<usize>,
    end: usize
}

impl Stored {
    /// Have `team` decode the scan in `room`: see [`Scan::new`]. `None` if it is
    /// not large enough to share.
    pub(crate) fn decode(
        team: &dyn Team, room: &mut Room, blocks: &[BlockTables], total: usize, interval: usize
    ) -> Option<Result<Stored, Unsound>> {
        let Room { data, ends, tables, lanes, .. } = room;
        let bytes = data.len() - PADDING;
        let count = (bytes / SMALLEST_STRETCH).min(team.size() * TO_A_THREAD);
        if count < 2 || ends.len() != total.div_ceil(interval) {
            return None;
        }
        let tables = &Tables::new(tables, blocks)?;
        let runs = match ends.len() {
            1 => {
                let share = bytes * SHARE / total;
                let size = bytes.saturating_sub(TAIL) / count;
                // The stretches of a sound scan have about as many as the image, but
                // a block can also take no more than two bits.
                let left = &AtomicUsize::new(total + count * MOST_BLOCKS);
                let stretches = collect(team, count, |at| {
                    let range = at * size..(at + 1) * size;
                    let decode = |own: &mut Room| {
                        decode_stretch(data, tables, &mut own.lanes, range, share, left)
                    };
                    Some(with_room(decode).unwrap_or_default())
                })?;
                match join(stretches, size, data, tables, lanes, total, share) {
                    Ok(runs) => runs,
                    Err(unsound) => return Some(Err(unsound)),
                }
            }
            all => {
                let each = all.div_ceil(count);
                collect(team, all.div_ceil(each), |at| {
                    let first = at * each;
                    let start = if at == 0 { 0 } else { ends[first - 1] };
                    let ends = &ends[first..all.min(first + each)];
                    let first = first * interval;
                    let count = (total - first).min(each * interval);
                    with_room(|own| {
                        let lanes = &mut own.lanes;
                        let mut scan =
                            Scan::new(data, (start, ends), tables, lanes, count, interval)?;
                        let mut blocks = Vec::with_capacity(count);
                        while blocks.len() < count {
                            blocks.extend_from_slice(scan.blocks(count - blocks.len())?.values);
                        }
                        Some(Run { first, skipped: 0, blocks })
                    })
                })?
            }
        };
        Some(Ok(Stored { runs, interval, pieces: count }))
    }

    /// Its blocks from the one numbered `at` on.
    pub(crate) fn from(&self, at: usize) -> Following<'_> {
        Following { stored: self, at }
    }
}

/// Add blocks, and if that takes new memory have a quarter more: a `Vec` left to
/// itself doubles, and these are most of what a decode holds.
fn extend(blocks: &mut Vec<[i16; 64]>, new: &[[i16; 64]]) -> Option<()> {
    if blocks.capacity() - blocks.len() < new.len() {
        blocks.try_reserve_exact(new.len().max(blocks.len() / 4)).ok()?;
    }
    blocks.extend_from_slice(new);
    Some(())
}

/// Decode the blocks that start in some bytes of a scan. `None` if they would be
/// more than are `left` of those that the stretches may have.
fn decode_stretch(
    data: &[u8], tables: &Tables, lanes: &mut [Lane; LANES], bytes: Range<usize>, share: usize,
    left: &AtomicUsize
) -> Option<Stretch> {
    let mut stretch = Stretch::default();
    // The guess is run past the point where it most often falls into step, with
    // nothing to be said for what comes before.
    let lane = &mut lanes[0];
    lane.clear(0);
    lane.start(data, bytes.start * 8, 0);
    while lane.block() < 4 * KEPT && lane.reader.bit() / 8 < bytes.end {
        lane.step(data, tables);
    }
    lane.finish_block(data, tables);
    stretch.wrong = lane.damaged;
    stretch.starts.extend(lane.starts(bytes.start * 8, lane.block()));
    let blocks = 0..lane.block();
    stretch.blocks.try_reserve(bytes.len() * SHARE / share.max(1) * 9 / 8).ok()?;
    stretch.blocks.extend_from_slice(&lane.values.as_chunks().0[blocks.clone()]);
    let start = (lane.reader.bit(), blocks.end % tables.mcu.len());
    decode_on(stretch, start, data, tables, lanes, bytes.end, share, left)
}

/// Add to a stretch the blocks up to byte `stop`, from a bit on where one starts
/// that has the number `in_mcu` in its MCU.
fn decode_on(
    mut stretch: Stretch, (bit, in_mcu): (usize, usize), data: &[u8], tables: &Tables,
    lanes: &mut [Lane; LANES], stop: usize, share: usize, left: &AtomicUsize
) -> Option<Stretch> {
    let mut scan = Scan {
        data,
        tables,
        bit,
        in_mcu,
        lanes,
        ends: &[],
        interval: usize::MAX,
        waiting: 0,
        end: data.len() - PADDING,
        limit: stop,
        // As far as is known.
        left: usize::MAX,
        share,
        missed: 0,
        alone: 0,
        ready: Default::default()
    };
    while scan.bit / 8 < stop {
        scan.decode_parts().ok()?;
        let new = scan.ready.iter().map(|ready| ready.blocks.len()).sum();
        left.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |left| left.checked_sub(new)).ok()?;
        for ready in scan.ready.drain(..) {
            let values = scan.lanes[ready.lane].values.as_chunks().0;
            extend(&mut stretch.blocks, &values[ready.blocks])?;
        }
    }
    stretch.end = scan.bit;
    Some(stretch)
}

/// Run the end of each stretch on into the next, and the last to the scan's end.
/// One that is not met is decoded again: where it starts is then known. They are
/// `size` bytes apart.
fn join(
    stretches: Vec<Stretch>, size: usize, data: &[u8], tables: &Tables,
    lanes: &mut [Lane; LANES], total: usize, share: usize
) -> Result<Vec<Run>, Unsound> {
    let mut runs = Vec::with_capacity(2 * stretches.len());
    let (mut number, mut skipped) = (0, 0);
    let mut later = stretches.into_iter().zip(1..).peekable();
    while let Some((stretch, _)) = later.next() {
        if skipped < stretch.wrong {
            return Err(Unsound);
        }
        let first = number;
        number += stretch.blocks.len() - skipped;
        runs.push(Run { first, skipped, blocks: stretch.blocks });

        let left = total.checked_sub(number).ok_or(Unsound)?;
        let from = number % tables.mcu.len();
        let lane = &mut lanes[0];
        lane.clear(from);
        lane.start(data, stretch.end, 0);
        let mut met = None;
        match later.peek() {
            Some((next, _)) => {
                met = lane.meet(next.starts.iter().copied(), data, tables);
                met = met.filter(|&met| met >= next.wrong);
            }
            None if left > MOST_BLOCKS => return Err(Unsound),
            None => lane.finish(&(from..from + left), data.len() - PADDING, data, tables)?
        }
        if lane.damaged > from {
            return Err(Unsound);
        }
        let blocks = lane.values.as_chunks().0[from..lane.block()].to_vec();
        let first = number;
        number += blocks.len();
        runs.push(Run { first, skipped: 0, blocks });

        skipped = met.unwrap_or(0);
        if let (None, Some((next, at))) = (met, later.peek_mut()) {
            let start = (lane.reader.bit(), number % tables.mcu.len());
            let left = &AtomicUsize::new(total.checked_sub(number).ok_or(Unsound)?);
            let stretch = Stretch::default();
            let again = decode_on(stretch, start, data, tables, lanes, *at * size, share, left);
            *next = again.ok_or(Unsound)?;
        }
    }
    if number == total { Ok(runs) } else { Err(Unsound) }
}

/// The blocks of a [`Stored`] scan, one after another.
pub(crate) struct Following<'a> {
    stored: &'a Stored,
    at: usize
}

impl Source for Following<'_> {
    fn blocks(&mut self, most: usize) -> Option<Blocks<'_>> {
        let Stored { runs, interval, .. } = self.stored;
        // The last run that starts here or before: others here are empty.
        let run = &runs[runs.partition_point(|run| run.first <= self.at).checked_sub(1)?];
        let blocks = run.blocks.get(run.skipped + self.at - run.first..)?;
        let in_interval = self.at % interval;
        let count = blocks.len().min(most).min(interval - in_interval);
        self.at += count;
        (count > 0).then_some(Blocks { values: &blocks[..count], restart: in_interval == 0 })
    }
}
