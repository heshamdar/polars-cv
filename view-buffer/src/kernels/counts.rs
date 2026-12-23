//! Counting the elements of an 8- or 16-bit buffer by value: the one pass
//! equalization, histograms and percentiles read their answers from.

use crate::core::order::Ranked;
use crate::core::strided::RunSink;
use std::marker::PhantomData;

/// Whether `n` elements of `T` are counted by value at less cost than any
/// per-element work: when they outnumber the counters to zero and add up
/// (and each counter can hold them all).
pub(crate) fn is_countable<T: Ranked>(n: usize) -> bool {
    (T::DOMAIN..=u32::MAX as usize).contains(&n)
}

/// How many elements of each of `channels` interleaved channels hold each
/// value of `T`.
///
/// A channel is counted in several tables, added up at the end: consecutive
/// elements then increment different counters, where in one table each
/// increment of a flat region waits on the store of the one before (1.5 ns
/// an element rather than 0.2).
pub(crate) struct Counts<T> {
    /// `tables × T::DOMAIN` counters: element `j` of each run of `tables` (a
    /// whole number of pixels) counts into table `j`, of channel
    /// `j % channels`.
    counters: Vec<u32>,
    tables: usize,
    channels: usize,
    _value: PhantomData<fn(T)>,
}

impl<T: Ranked> Counts<T> {
    pub(crate) fn new(channels: usize) -> Self {
        // Two of the 16-bit types' 256 KiB tables: four miss the cache more
        // than they save. Images of more channels are rare, and their equal
        // neighbours are apart already.
        let split = match channels {
            1..=4 if T::DOMAIN == 256 => 4,
            1..=4 => 2,
            _ => 1,
        };
        let tables = split * channels;
        Counts {
            counters: vec![0; tables * T::DOMAIN],
            tables,
            channels,
            _value: PhantomData,
        }
    }

    /// Each channel's count of the value of each rank.
    pub(crate) fn per_channel(self) -> Vec<Vec<u32>> {
        let mut totals = vec![vec![0u32; T::DOMAIN]; self.channels];
        for (j, table) in self.counters.chunks_exact(T::DOMAIN).enumerate() {
            for (total, &n) in totals[j % self.channels].iter_mut().zip(table) {
                *total += n;
            }
        }
        totals
    }

    /// Counts whole runs of `K` elements, one into each of the `K` tables,
    /// then the pixels left over.
    #[inline(always)]
    fn add<const K: usize>(&mut self, run: &[T]) {
        let counters = &mut self.counters[..K * T::DOMAIN];
        let (runs, tail) = run.as_chunks::<K>();
        for run in runs {
            for j in 0..K {
                counters[j * T::DOMAIN + run[j].rank()] += 1;
            }
        }
        for (j, x) in tail.iter().enumerate() {
            counters[j * T::DOMAIN + x.rank()] += 1;
        }
    }
}

impl<T: Ranked> RunSink<T> for Counts<T> {
    /// Counts a run of whole pixels.
    #[inline(always)]
    fn take(&mut self, run: &[T]) {
        debug_assert!(run.len().is_multiple_of(self.channels));
        match self.tables {
            2 => self.add::<2>(run),
            4 => self.add::<4>(run),
            8 => self.add::<8>(run),
            12 => self.add::<12>(run),
            16 => self.add::<16>(run),
            tables => {
                for px in run.chunks(tables) {
                    for (j, x) in px.iter().enumerate() {
                        self.counters[j * T::DOMAIN + x.rank()] += 1;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Any channel count and any split into runs of whole pixels, against
    /// one increment per element.
    #[test]
    fn counts_are_one_increment_per_element() {
        fn check<T: Ranked>() {
            for channels in 1..=6 {
                for pixels in [0usize, 1, 2, 5, 16, 69, 700] {
                    let values: Vec<T> = (0..pixels * channels)
                        .map(|i| T::of_rank((i * i * 31 + i / 7) % T::DOMAIN))
                        .collect();
                    let mut want = vec![vec![0u32; T::DOMAIN]; channels];
                    for (i, x) in values.iter().enumerate() {
                        want[i % channels][x.rank()] += 1;
                    }
                    for run in [1, 3, 64, 1000] {
                        let mut counts = Counts::<T>::new(channels);
                        for run in values.chunks(run * channels) {
                            counts.take(run);
                        }
                        assert_eq!(counts.per_channel(), want, "{channels} {pixels} {run}");
                    }
                }
            }
        }
        check::<u8>();
        check::<i8>();
        check::<u16>();
        check::<i16>();
    }

    #[test]
    fn a_type_is_counted_once_its_elements_outnumber_its_values() {
        assert!(!is_countable::<u8>(255) && is_countable::<u8>(256));
        assert!(!is_countable::<i16>(65_535) && is_countable::<i16>(65_536));
        assert!(!is_countable::<u8>(1 << 32));
        assert!(!is_countable::<f32>(1 << 31) && !is_countable::<u64>(1 << 31));
    }
}
