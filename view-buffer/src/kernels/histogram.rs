//! Histogram binning: which bin a value is in, every comparison exact, and
//! the edges, counting and quantizing loops behind `HistogramOp::execute`.

use crate::core::buffer::ViewBuffer;
use crate::core::convert::CastFrom;
use crate::core::cut::{AgainstCut, Cut};
use crate::core::dtype::ViewType;
use crate::ops::histogram::{check_range, HistogramClosed, HistogramOp, HistogramOutput};

/// Which bin a value is in, by numpy's rule, every comparison exact.
pub(crate) struct Binner {
    cuts: Vec<Cut>,
    closed: HistogramClosed,
    /// Equal-width edges: the bin is guessed arithmetically, then settled by
    /// the edges (a value on an edge can compute a bin low).
    uniform: Option<(f64, f64)>,
}

impl Binner {
    pub(crate) fn new(edges: &[f64], closed: HistogramClosed, uniform: bool) -> Self {
        let n = edges.len() - 1;
        Binner {
            cuts: edges.iter().map(|&e| Cut::of(e)).collect(),
            closed,
            uniform: uniform.then(|| (edges[0], (edges[n] - edges[0]) / n as f64)),
        }
    }

    /// Whether `x` is on the far side of interior edge `i`: it reaches it
    /// (left-closed) or exceeds it (right-closed). Monotone in `i`, so the
    /// bin is how many interior edges `x` passes -- `searchsorted`.
    #[inline(always)]
    fn passes<T: AgainstCut>(&self, x: T, i: usize) -> bool {
        match self.closed {
            HistogramClosed::Left => x.reaches(&self.cuts[i]),
            HistogramClosed::Right => x.above(&self.cuts[i]),
        }
    }

    #[inline(always)]
    pub(crate) fn of<T: AgainstCut>(&self, x: T) -> Option<usize>
    where
        f64: CastFrom<T>,
    {
        let n = self.cuts.len() - 1;
        // Inside [e_0, e_n] (NaN is inside nothing).
        if !x.reaches(&self.cuts[0]) || x.above(&self.cuts[n]) {
            return None;
        }
        let last = n - 1;
        let mut b = match self.uniform {
            Some((lo, width)) if width > 0.0 => {
                let xf = f64::cast_from(x);
                let guess = ((xf - lo) / width).floor();
                if guess.is_nan() || guess < 0.0 {
                    0
                } else {
                    (guess as usize).min(last)
                }
            }
            _ => {
                // Interior edges 1..n passed, by binary search.
                let interior = &self.cuts[1..n];
                return Some(interior.partition_point(|c| match self.closed {
                    HistogramClosed::Left => x.reaches(c),
                    HistogramClosed::Right => x.above(c),
                }));
            }
        };
        while b < last && self.passes(x, b + 1) {
            b += 1;
        }
        while b > 0 && !self.passes(x, b) {
            b -= 1;
        }
        Some(b)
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
        T: AgainstCut + PartialOrd,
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
                // The extremes as elements, so the edges can contain them
                // exactly; a NaN anywhere makes the range NaN.
                let mut it = data.iter().copied();
                let Some(first) = it.next() else {
                    return Ok(self.uniform_edges(-0.5, 0.5));
                };
                let (mut min, mut max) = (first, first);
                let mut nan = first.is_nan();
                for x in it {
                    nan |= x.is_nan();
                    if x < min {
                        min = x;
                    }
                    if x > max {
                        max = x;
                    }
                }
                let (mut lo, mut hi) = (to_f64(min), to_f64(max));
                if nan || !(lo.is_finite() && hi.is_finite()) {
                    let (lo, hi) = if nan { (f64::NAN, f64::NAN) } else { (lo, hi) };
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
        T: Copy + AgainstCut + PartialOrd + ViewType + 'static,
        f64: CastFrom<T>,
    {
        let data = buffer.as_slice::<T>();
        let shape = buffer.shape();
        let edges = self.edges_for(data)?;

        let num_bins = edges.len().saturating_sub(1);
        if num_bins == 0 {
            // Edge case: no bins
            return Ok(match self.output {
                HistogramOutput::Counts => {
                    ViewBuffer::from_vec_with_shape(Vec::<u64>::new(), vec![0])
                }
                HistogramOutput::Normalized => {
                    ViewBuffer::from_vec_with_shape(Vec::<f64>::new(), vec![0])
                }
                HistogramOutput::Quantized => {
                    ViewBuffer::from_vec_with_shape(vec![0u32; data.len()], shape.to_vec())
                }
                HistogramOutput::Edges => {
                    let len = edges.len();
                    ViewBuffer::from_vec_with_shape(edges, vec![len])
                }
                HistogramOutput::Buckets => {
                    ViewBuffer::from_vec_with_shape(Vec::<f64>::new(), vec![0, 4])
                }
            });
        }

        let mut counts = vec![0u64; num_bins];
        let mut quantized = if self.output == HistogramOutput::Quantized {
            Some(Vec::with_capacity(data.len()))
        } else {
            None
        };
        let bin = Binner::new(&edges, self.closed, self.explicit_edges().is_none());
        for &x in data {
            let b = bin.of(x);
            if let Some(b) = b {
                counts[b] += 1;
            }
            if let Some(ref mut q) = quantized {
                // In no bin: one past the last, as `np.digitize` puts it.
                q.push(b.unwrap_or(num_bins) as u32);
            }
        }

        // What was counted: NaN is in no bin, so the shares sum to 1 over the rest.
        let total = counts.iter().sum::<u64>() as f64;
        Ok(match self.output {
            HistogramOutput::Counts => ViewBuffer::from_vec_with_shape(counts, vec![num_bins]),
            HistogramOutput::Normalized => {
                let normalized: Vec<f64> = counts
                    .iter()
                    .map(|&c| if total > 0.0 { c as f64 / total } else { 0.0 })
                    .collect();
                ViewBuffer::from_vec_with_shape(normalized, vec![num_bins])
            }
            HistogramOutput::Quantized => {
                ViewBuffer::from_vec_with_shape(quantized.unwrap(), shape.to_vec())
            }
            HistogramOutput::Edges => {
                let len = edges.len();
                ViewBuffer::from_vec_with_shape(edges, vec![len])
            }
            HistogramOutput::Buckets => {
                let mut buckets = Vec::with_capacity(num_bins * 4);
                for i in 0..num_bins {
                    buckets.push(edges[i]);
                    buckets.push(edges[i + 1]);
                    buckets.push(counts[i] as f64);
                    buckets.push(if total > 0.0 {
                        counts[i] as f64 / total
                    } else {
                        0.0
                    });
                }
                ViewBuffer::from_vec_with_shape(buckets, vec![num_bins, 4])
            }
        })
    }
}
