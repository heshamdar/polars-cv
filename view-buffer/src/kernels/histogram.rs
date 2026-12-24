//! Histogram binning: which bin a value is in, every comparison exact, and
//! the edges, counting and quantizing loops behind `HistogramOp::execute`.

use crate::core::buffer::ViewBuffer;
use crate::core::convert::CastFrom;
use crate::core::cut::{AgainstCut, Cut};
use crate::core::dtype::ViewType;
use crate::core::order::Ranked;
use crate::core::strided::RunSink;
use crate::kernels::counts::{is_countable, Counts};
use crate::kernels::elementwise::through_table;
use crate::ops::histogram::{check_range, HistogramClosed, HistogramOp, HistogramOutput};
use crate::ops::util::extreme;
use std::cmp::Ordering;

/// Which bin a value is in, by numpy's rule, every comparison exact.
///
/// A value's *slot* is how many of the edges it is past: 0 below the first
/// edge (and for NaN), one more than its bin's index inside, and one for
/// every edge above the last. An edge is kept as the least value of `T` past
/// it, so a comparison with it is one of two elements, and the values of a
/// slot are a range of `T`'s.
pub(crate) struct Bins<T> {
    /// The least value past each edge, in order: that reaches it, or, for the
    /// last edge and right-closed interior ones, that exceeds it. It ends
    /// where no value of `T` is past an edge.
    firsts: Vec<T>,
    /// How many bins there are.
    n: usize,
    /// Which of `firsts` is nearest a value, where arithmetic can tell.
    nearest: Option<Nearest>,
    /// About where in `firsts` a value is, where the edges are evenly spaced.
    even: Option<Even>,
}

/// The place, in a list of values near enough evenly spaced, of the one
/// nearest `x`: `(x - from) * per_step + 1`, rounded, where `from` is the
/// value in place 1 and `last` the last place.
#[derive(Clone, Copy)]
struct Nearest {
    from: f32,
    per_step: f32,
    last: f32,
}

impl Nearest {
    /// For `firsts`, or `None` when they are not evenly enough spaced for it:
    /// edges of different widths, or too close for an f32 to tell apart.
    fn among<T: Ranked>(firsts: &[T]) -> Option<Self>
    where
        f64: CastFrom<T>,
        f32: CastFrom<T>,
    {
        // The line runs through the interior edges: of an integer type, the
        // outer ones, closed the other way, may be one off it.
        let &[_, from, .., to, _] = firsts else {
            return None;
        };
        let near = Nearest {
            from: f32::cast_from(from),
            per_step: ((firsts.len() - 3) as f64 / (f64::cast_from(to) - f64::cast_from(from)))
                as f32,
            last: (firsts.len() - 1) as f32,
        };
        // `place` never decreases, so when each of `firsts` is its own
        // nearest, a value between two has one of the two.
        let own = |(i, &first)| near.place(first) == i;
        firsts.iter().enumerate().all(own).then_some(near)
    }

    /// Never less for a greater `x`, and 0 for a NaN.
    #[inline(always)]
    fn place<T>(self, x: T) -> usize
    where
        f32: CastFrom<T>,
    {
        let i = (f32::cast_from(x) - self.from) * self.per_step + 1.5;
        let i = if i > 0.0 { i } else { 0.0 };
        let i = if i < self.last { i } else { self.last };
        // Bounded by `last`, so the cast to an i32, the one a vector has,
        // saturates only past 2^31 edges, where it is no place's own.
        i as i32 as usize
    }
}

/// The slot of `x` among evenly spaced edges, to within a few: `(x - from) *
/// per_step + 1`, where `from` is the first edge.
#[derive(Clone, Copy)]
struct Even {
    from: f64,
    per_step: f64,
}

impl Even {
    /// For `edges`, or `None` when one is a bin or more off the line.
    fn among(edges: &[f64]) -> Option<Self> {
        let &[from, .., to] = edges else {
            return None;
        };
        let per_step = (edges.len() - 1) as f64 / (to - from);
        let near = |(i, &edge): (usize, &f64)| ((edge - from) * per_step - i as f64).abs() < 1.0;
        let even = edges.iter().enumerate().all(near);
        even.then_some(Even { from, per_step })
    }

    /// How many of `firsts` are at most `x`: a step or two from the guess.
    #[inline(always)]
    fn slot<T>(self, x: T, firsts: &[T]) -> usize
    where
        T: Copy + PartialOrd,
        f64: CastFrom<T>,
    {
        let guess = (f64::cast_from(x) - self.from) * self.per_step + 1.0;
        // A NaN casts to 0, and stays there.
        let mut slot = (guess as usize).min(firsts.len());
        while slot > 0 && x < firsts[slot - 1] {
            slot -= 1;
        }
        while slot < firsts.len() && x >= firsts[slot] {
            slot += 1;
        }
        slot
    }
}

/// Elements a block: their slots are found together, on the stack.
const BLOCK: usize = 256;

impl<T> Bins<T>
where
    T: AgainstCut + PartialOrd + Ranked,
    f64: CastFrom<T>,
    f32: CastFrom<T>,
{
    pub(crate) fn new(edges: &[f64], closed: HistogramClosed) -> Self {
        let n = edges.len().saturating_sub(1);
        let first_past = |(i, &edge): (usize, &f64)| {
            let reached = i == 0 || (i < n && closed == HistogramClosed::Left);
            if reached {
                T::first_reaching(&Cut::of(edge))
            } else {
                T::first_above(&Cut::of(edge))
            }
        };
        let firsts: Vec<T> = edges.iter().enumerate().map_while(first_past).collect();
        Bins {
            nearest: Nearest::among(&firsts),
            even: Even::among(edges),
            firsts,
            n,
        }
    }

    /// Writes the slot of each of `values` to `out`, as long.
    fn slots(&self, values: &[T], out: &mut [u32]) {
        let firsts = &self.firsts[..];
        let Some(nearest) = self.nearest else {
            for (slot, &x) in out.iter_mut().zip(values) {
                *slot = match self.even {
                    Some(even) => even.slot(x, firsts),
                    None => firsts.partition_point(|&first| x >= first),
                } as u32;
            }
            return;
        };
        for (slot, &x) in out.iter_mut().zip(values) {
            *slot = nearest.place(x) as u32;
        }
        // The value is on one side of the nearest edge or the other.
        for (slot, &x) in out.iter_mut().zip(values) {
            *slot += u32::from(x >= firsts[*slot as usize]);
        }
    }

    /// How many of `values` are in each bin.
    fn counts(&self, values: &[T]) -> Vec<u64> {
        if is_countable::<T>(values.len()) {
            let mut counts = Counts::<T>::new(1);
            counts.take(values);
            let of_value = counts.per_channel().swap_remove(0);
            let sum = |of_value: &[u32]| of_value.iter().map(|&n| u64::from(n)).sum();
            return self.ranks().map(|bin| sum(&of_value[bin])).collect();
        }
        // Four tables, as `Counts`: neighbours are often in one bin.
        const TABLES: usize = 4;
        let slots = self.n + 2;
        let mut counters = vec![0u64; TABLES * slots];
        let mut block = [0u32; BLOCK];
        for values in values.chunks(BLOCK) {
            let block = &mut block[..values.len()];
            self.slots(values, block);
            let (fours, rest) = block.as_chunks::<TABLES>();
            for four in fours {
                for (j, &slot) in four.iter().enumerate() {
                    counters[j * slots + slot as usize] += 1;
                }
            }
            for &slot in rest {
                counters[slot as usize] += 1;
            }
        }
        (1..=self.n)
            .map(|slot| (0..TABLES).map(|j| counters[j * slots + slot]).sum())
            .collect()
    }

    /// The index of the bin of each element of the packed `buffer`, and `n`
    /// for one in none, one past the last bin, as `np.digitize` puts it.
    fn quantized(&self, buffer: &ViewBuffer) -> ViewBuffer {
        let none = self.n as u32;
        let values = buffer.as_slice::<T>();
        if is_countable::<T>(values.len()) {
            let mut of_value = vec![none; T::DOMAIN];
            for (bin, ranks) in self.ranks().enumerate() {
                of_value[ranks].fill(bin as u32);
            }
            return through_table::<T, u32>(buffer, of_value);
        }
        let mut out = vec![0u32; values.len()];
        for (out, values) in out.chunks_mut(BLOCK).zip(values.chunks(BLOCK)) {
            self.slots(values, out);
            for slot in out {
                *slot = slot.wrapping_sub(1).min(none);
            }
        }
        ViewBuffer::from_vec_with_shape(out, buffer.shape().to_vec())
    }

    /// The ranks of each bin's values.
    fn ranks(&self) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
        let start = |i: usize| self.firsts.get(i).map_or(T::DOMAIN, |first| first.rank());
        (0..self.n).map(move |bin| start(bin)..start(bin + 1))
    }
}

impl HistogramOp {
    /// The equal-width edges over `[lo, hi]`, the last exactly `hi` (as
    /// `np.linspace`), so the top of the range is not lost to rounding.
    fn uniform_edges(&self, lo: f64, hi: f64) -> Vec<f64> {
        let bins = self.bin_count();
        let width = (hi - lo) / bins as f64;
        let mut e: Vec<f64> = (0..bins).map(|i| lo + i as f64 * width).collect();
        e.push(hi);
        e
    }

    /// The edges: given, or equal-width over the given or detected range.
    fn edges_for<T>(&self, data: &[T]) -> Result<Vec<f64>, String>
    where
        T: AgainstCut + PartialOrd + Default,
        f64: CastFrom<T>,
    {
        if let Some(e) = self.explicit_edges() {
            return Ok(e);
        }
        let to_f64 = f64::cast_from;
        let (lo, hi) = match self.value_range() {
            // `check` refused a bad range already; an engine caller that
            // skipped it meets the same rule here.
            Some((min, max)) => {
                check_range(min, max)?;
                (min, max)
            }
            None => {
                if data.is_empty() {
                    return Ok(self.uniform_edges(-0.5, 0.5));
                }
                // The extremes as elements, so the edges can contain them
                // exactly; a NaN anywhere is both.
                let min = extreme(data, Ordering::Less);
                let max = extreme(data, Ordering::Greater);
                let (mut lo, mut hi) = (to_f64(min), to_f64(max));
                if !(lo.is_finite() && hi.is_finite()) {
                    return Err(format!(
                        "autodetected range of [{lo}, {hi}] is not finite; \
                         pass `range=` or explicit bin edges"
                    ));
                }
                // An extreme f64 rounded past widens outward until it is
                // inside, so a detected range drops nothing.
                while !min.reaches(&Cut::of(lo)) {
                    lo = lo.next_down();
                }
                while max.above(&Cut::of(hi)) {
                    hi = hi.next_up();
                }
                (lo, hi)
            }
        };
        // A zero-width range widens by 0.5 each way, as numpy's.
        if hi - lo == 0.0 {
            return Ok(self.uniform_edges(lo - 0.5, hi + 0.5));
        }
        Ok(self.uniform_edges(lo, hi))
    }

    pub(crate) fn execute_typed<T>(&self, buffer: &ViewBuffer) -> Result<ViewBuffer, String>
    where
        T: AgainstCut + PartialOrd + Ranked + Default,
        f64: CastFrom<T>,
        f32: CastFrom<T>,
    {
        let data = buffer.as_slice::<T>();
        let edges = self.edges_for(data)?;
        let bins = Bins::<T>::new(&edges, self.closed);
        Ok(match self.output {
            HistogramOutput::Counts => vector(bins.counts(data)),
            HistogramOutput::Normalized => vector(shares(&bins.counts(data))),
            HistogramOutput::Quantized => bins.quantized(buffer),
            HistogramOutput::Edges => vector(edges),
            HistogramOutput::Buckets => {
                let counts = bins.counts(data);
                let counted = edges.windows(2).zip(counts.iter().zip(shares(&counts)));
                let buckets: Vec<f64> = counted
                    .flat_map(|(edge, (&count, share))| [edge[0], edge[1], count as f64, share])
                    .collect();
                ViewBuffer::from_vec_with_shape(buckets, vec![counts.len(), 4])
            }
        })
    }
}

fn vector<T: ViewType>(values: Vec<T>) -> ViewBuffer {
    let len = values.len();
    ViewBuffer::from_vec_with_shape(values, vec![len])
}

/// Each count's share of all that was counted: a value in no bin is not, so
/// the shares sum to 1 over the rest (each is 0 when nothing was).
fn shares(counts: &[u64]) -> Vec<f64> {
    let total = counts.iter().sum::<u64>() as f64;
    let share = |&count: &u64| {
        if total > 0.0 {
            count as f64 / total
        } else {
            0.0
        }
    };
    counts.iter().map(share).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::dtype::{with_dtype, DType};
    use HistogramClosed::{Left, Right};

    /// The bin of `x` before the slots, one element at a time: inside the
    /// outer edges, then one bin on for each interior edge it passes.
    fn one_bin<T: AgainstCut>(x: T, edges: &[Cut], closed: HistogramClosed) -> Option<usize> {
        let (first, last) = (edges.first()?, edges.last()?);
        if !x.reaches(first) || x.above(last) {
            return None;
        }
        let passes = |edge: &&Cut| match closed {
            Left => x.reaches(edge),
            Right => x.above(edge),
        };
        Some(edges[1..edges.len() - 1].iter().take_while(passes).count())
    }

    /// Edges of every kind: evenly spaced and not, with ties, open, as far
    /// from zero as an f32 cannot resolve, whole and part integers wide, and
    /// past the ends of the small types.
    fn edge_sets() -> Vec<Vec<f64>> {
        let mut sets = vec![
            vec![0.0, 1.0],
            vec![0.0, 0.0],
            vec![0.0, 1.0, 1.0, 1.0, 2.0],
            vec![-3.0, -2.5, 0.0, 7.0, 7.5, 100.0, 1000.0],
            vec![f64::NEG_INFINITY, 0.0, f64::INFINITY],
            vec![f64::NEG_INFINITY, 0.0, 10.0, 20.0, 30.0, f64::INFINITY],
            vec![
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
                1.0,
                2.0,
                f64::INFINITY,
            ],
            vec![-1e300, -1e39, 0.0, 1e39, 1e300],
        ];
        for (lo, hi) in [
            (0.0, 256.0),
            (0.0, 255.0),
            (-0.5, 0.5),
            (0.1, 299.7),
            (-1024.0, 3071.0),
            (0.0, 65536.0),
            (-40000.0, 70000.0),
            (1e6, 1e6 + 1.0),
            (2f64.powi(53), 2f64.powi(53) + 64.0),
            (-1e30, 1e30),
        ] {
            for bins in [1, 2, 3, 4, 7, 256] {
                sets.push(HistogramOp::new(bins).uniform_edges(lo, hi));
            }
        }
        sets
    }

    /// Values on, and either side of, each edge, the special ones, and some
    /// in between: every value of an 8- or 16-bit type is one.
    fn values_about<T: Ranked + CastFrom<f64>>(edges: &[f64]) -> Vec<T> {
        if T::DOMAIN <= 1 << 16 {
            return (0..T::DOMAIN).map(T::of_rank).collect();
        }
        let mut near = vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0, 0.0];
        for (i, &edge) in edges.iter().enumerate() {
            let next = edges[(i + 1) % edges.len()];
            near.extend([
                edge,
                edge.next_up(),
                edge.next_down(),
                edge + 1.0,
                edge - 1.0,
            ]);
            near.push(edge / 2.0 + next / 2.0);
        }
        let mut values: Vec<T> = crate::core::convert::convert_slice(&near);
        for i in 0..values.len() {
            let rank = values[i].rank();
            values.extend([rank.wrapping_add(1), rank.wrapping_sub(1)].map(T::of_rank));
        }
        values
    }

    /// Counts and quantized indices, by value and element by element, are
    /// one bin per element.
    #[test]
    fn every_value_is_in_the_bin_its_edges_give() {
        for edges in edge_sets() {
            let cuts: Vec<Cut> = edges.iter().map(|&e| Cut::of(e)).collect();
            let n = edges.len() - 1;
            for (&dtype, closed) in DType::ALL.iter().flat_map(|d| [(d, Left), (d, Right)]) {
                with_dtype!(dtype, T => {
                    let all = values_about::<T>(&edges);
                    let bins = Bins::<T>::new(&edges, closed);
                    let want: Vec<_> = all.iter().map(|&x| one_bin(x, &cuts, closed)).collect();
                    // All of them, and few enough not to count by value.
                    for len in [all.len(), all.len().min(200), 3, 0] {
                        let (all, want) = (&all[..len], &want[..len]);
                        let mut counts = vec![0u64; n];
                        want.iter().flatten().for_each(|&bin| counts[bin] += 1);
                        let case = format!("{dtype:?} {closed:?} {len} of {edges:?}");
                        assert_eq!(bins.counts(all), counts, "{case}");
                        let buf = ViewBuffer::from_vec_with_shape(all.to_vec(), vec![len, 1]);
                        let got = bins.quantized(&buf);
                        assert_eq!(got.shape(), [len, 1]);
                        for ((&got, want), x) in got.as_slice::<u32>().iter().zip(want).zip(all) {
                            let want = want.unwrap_or(n);
                            assert_eq!(got as usize, want, "{x:?} in {case}");
                        }
                    }
                });
            }
        }
    }

    /// The edges histograms have most often are found by arithmetic, not
    /// searched for: a search is correct too, so nothing else would tell.
    #[test]
    fn even_edges_are_found_by_arithmetic() {
        fn found<T>(edges: &[f64]) -> bool
        where
            T: AgainstCut + PartialOrd + Ranked,
            f64: CastFrom<T>,
            f32: CastFrom<T>,
        {
            [Left, Right]
                .iter()
                .all(|&c| Bins::<T>::new(edges, c).nearest.is_some())
        }
        for (lo, hi) in [
            (0.0, 256.0),
            (0.0, 255.0),
            (-1024.0, 3071.0),
            (0.0, 65535.0),
        ] {
            let edges = HistogramOp::new(256).uniform_edges(lo, hi);
            assert!(found::<f32>(&edges) && found::<f64>(&edges), "[{lo}, {hi}]");
            assert!(found::<i32>(&edges), "[{lo}, {hi}]");
        }
        let unit = HistogramOp::new(100).uniform_edges(0.0, 1.0);
        assert!(found::<f32>(&unit) && !found::<i32>(&unit));
        // Bins narrower than an integer, or than an f32 resolves out there.
        let far = HistogramOp::new(4096).uniform_edges(1e6, 1e6 + 1.0);
        assert!(!found::<f64>(&far));
        let uneven = [0.0, 1.0, 10.0, 100.0, 1000.0];
        assert!(!found::<f32>(&uneven));
        let even = |edges: &[f64]| Bins::<f64>::new(edges, Left).even.is_some();
        assert!(even(&unit) && even(&far) && !even(&uneven));
    }

    /// The detected range is the least and greatest element, one comparison
    /// after another, or the error a range that is not finite gives.
    #[test]
    fn a_detected_range_is_the_extremes_of_the_elements() {
        for &dtype in DType::ALL {
            with_dtype!(dtype, T => for n in (1..70).chain([700]) {
                let all: Vec<T> = values_about(&[-2.0, 300.0]);
                for start in [0, 5, 40] {
                    let values: Vec<T> =
                        (0..n).map(|i| all[(start + i * 7) % all.len()]).collect();
                    let is_nan = |x: &T| x.partial_cmp(x).is_none();
                    let (mut min, mut max) = (values[0], values[0]);
                    for &x in &values {
                        min = if x < min { x } else { min };
                        max = if x > max { x } else { max };
                    }
                    let finite = [min, max].iter().all(|&x| f64::cast_from(x).is_finite());
                    let got = HistogramOp::new(4).edges_for(&values);
                    if finite && !values.iter().any(is_nan) {
                        let edges = got.unwrap();
                        let past = |x: T, edge: f64| (x.reaches(&Cut::of(edge)), x.above(&Cut::of(edge)));
                        let case = format!("{dtype:?} {values:?}: {edges:?}");
                        assert!(past(min, edges[0]).0 && !past(max, edges[4]).1, "{case}");
                        // No wider than it takes, unless there is no width.
                        if f64::cast_from(min) < f64::cast_from(max) {
                            assert!(!past(min, edges[0].next_up()).0, "{case}");
                            assert!(past(max, edges[4].next_down()).1, "{case}");
                        }
                    } else {
                        assert!(got.is_err_and(|e| e.contains("not finite")), "{values:?}");
                    }
                }
            });
        }
    }
}
