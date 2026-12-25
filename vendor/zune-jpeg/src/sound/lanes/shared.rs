//! A scan shared out between threads.
//!
//! What lanes do on one core, a level up: each thread has a stretch of the scan
//! to itself, which it decodes from a guess with lanes of its own. Afterwards
//! the end of each stretch is run on until it meets the next one's blocks.
//! Restart intervals are shared out whole, with nothing to guess: to each thread
//! those that start in its stretch.

use alloc::vec::Vec;
use core::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use super::{
    with_room, BlockTables, Blocks, Count, Lane, Room, Scan, Source, Tables, Unsound, KEPT, LANES,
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

/// The blocks of a scan, all that are wanted.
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
        team: &dyn Team, room: &mut Room, blocks: &[BlockTables], count: Count
    ) -> Option<Result<Stored, Unsound>> {
        let Count { total, wanted, interval } = count;
        let Room { data, ends, tables, lanes, .. } = room;
        let all = data.len() - PADDING;
        let share = all * SHARE / total;
        // Up to where the blocks that are wanted end, and some more: the rows of a photo
        // differ, and what is missing then is decoded alone.
        let bytes = all.min(all * wanted / total * 9 / 8);
        let pieces = (bytes / SMALLEST_STRETCH).min(team.size() * TO_A_THREAD);
        if pieces < 2 || ends.len() != total.div_ceil(interval) {
            return None;
        }
        let tables = &Tables::new(tables, blocks)?;
        let runs = match ends.len() {
            1 => {
                let size = bytes.saturating_sub(TAIL) / pieces;
                // The stretches of a sound scan have about as many as the image, but
                // a block can also take no more than two bits.
                let left = &AtomicUsize::new(total + pieces * MOST_BLOCKS);
                let stretches = collect(team, pieces, |at| {
                    let range = at * size..(at + 1) * size;
                    let decode = |own: &mut Room| {
                        decode_stretch(data, tables, &mut own.lanes, range, share, left)
                    };
                    Some(with_room(decode).unwrap_or_default())
                })?;
                match join(stretches, size, data, tables, lanes, count, share) {
                    Ok(runs) => runs,
                    Err(unsound) => return Some(Err(unsound)),
                }
            }
            _ => {
                // How many intervals start before a stretch, and so which start in it:
                // none, if a long one reaches past it.
                let intervals = wanted.div_ceil(interval);
                let size = ends[intervals - 1] / pieces + 1;
                let before = |at: usize| match at {
                    0 => 0,
                    _ => 1 + ends[..intervals - 1].partition_point(|&end| end < at * size)
                };
                let groups = (0..pieces).map(|at| before(at)..before(at + 1));
                let groups: Vec<_> = groups.filter(|group| !group.is_empty()).collect();
                collect(team, groups.len(), |at| {
                    let Range { start, end } = groups[at];
                    let from = if start == 0 { 0 } else { ends[start - 1] };
                    let (ends, first) = (&ends[start..end], start * interval);
                    let total = (total - first).min(ends.len() * interval);
                    let wanted = total.min(wanted - first);
                    with_room(|own| {
                        let lanes = &mut own.lanes;
                        let own = Count { total, wanted, interval };
                        let mut scan = Scan::new(data, (from, ends), tables, lanes, own)?;
                        let mut blocks = Vec::with_capacity(wanted);
                        while blocks.len() < wanted {
                            blocks.extend_from_slice(scan.blocks(wanted - blocks.len())?.values);
                        }
                        Some(Run { first, skipped: 0, blocks })
                    })
                })?
            }
        };
        Some(Ok(Stored { runs, interval, pieces }))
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

/// A scan from a bit on where a block starts that has the number `in_mcu` in its
/// MCU, up to byte `limit`. `left` is how many blocks there are from there on, and
/// how many of them are wanted.
fn scan_from<'t>(
    (bit, in_mcu): (usize, usize), data: &'t [u8], tables: &'t Tables<'t>,
    lanes: &'t mut [Lane; LANES], limit: usize, share: usize, (left, wanted): (usize, usize)
) -> Scan<'t> {
    Scan {
        data,
        tables,
        bit,
        in_mcu,
        lanes,
        ends: &[],
        interval: usize::MAX,
        waiting: 0,
        end: data.len() - PADDING,
        limit,
        left,
        wanted,
        share,
        missed: 0,
        alone: 0,
        ready: Default::default()
    }
}

/// Add to a stretch the blocks up to byte `stop`, from the start of one on.
fn decode_on(
    mut stretch: Stretch, start: (usize, usize), data: &[u8], tables: &Tables,
    lanes: &mut [Lane; LANES], stop: usize, share: usize, left: &AtomicUsize
) -> Option<Stretch> {
    // How many blocks are left is not known.
    let any = (usize::MAX, usize::MAX);
    let mut scan = scan_from(start, data, tables, lanes, stop, share, any);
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

/// Run the end of each stretch on into the next, and the last to the scan's end, or
/// until there are as many blocks as are wanted. One that is not met is decoded
/// again: where it starts is then known. They are `size` bytes apart.
fn join(
    stretches: Vec<Stretch>, size: usize, data: &[u8], tables: &Tables,
    lanes: &mut [Lane; LANES], Count { total, wanted, .. }: Count, share: usize
) -> Result<Vec<Run>, Unsound> {
    let mut runs = Vec::with_capacity(2 * stretches.len());
    let (mut number, mut skipped) = (0, 0);
    let mut later = stretches.into_iter().zip(1..).peekable();
    let end = data.len() - PADDING;
    while let Some((stretch, _)) = later.next() {
        if skipped < stretch.wrong {
            return Err(Unsound);
        }
        let first = number;
        number += stretch.blocks.len() - skipped;
        runs.push(Run { first, skipped, blocks: stretch.blocks });

        let left = total.checked_sub(number).ok_or(Unsound)?;
        let from = number % tables.mcu.len();
        if wanted < total && (number >= wanted || later.peek().is_none()) {
            let (start, some) = ((stretch.end, from), (left, wanted.saturating_sub(number)));
            let limit = end.saturating_sub(TAIL);
            let mut rest = scan_from(start, data, tables, lanes, limit, share, some);
            while number < wanted {
                let blocks = rest.blocks(wanted - number).ok_or(Unsound)?.values.to_vec();
                let first = number;
                number += blocks.len();
                runs.push(Run { first, skipped: 0, blocks });
            }
            return Ok(runs);
        }
        let lane = &mut lanes[0];
        lane.clear(from);
        lane.start(data, stretch.end, 0);
        let mut met = None;
        match later.peek() {
            Some((next, _)) => {
                met = lane.meet(next.starts.iter().copied(), data, tables);
            }
            None if left > MOST_BLOCKS => return Err(Unsound),
            None => lane.finish(&(from..from + left), end, data, tables)?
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
