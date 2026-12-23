//! Lookup-table reads of a u8/u16 buffer: its largest value, for the range
//! check, and a palette's pixels.

use crate::core::buffer::ViewBuffer;
use crate::core::dtype::DType;

/// The largest value of a u8/u16 buffer (`None` when it is empty), read in
/// place whatever its layout.
pub(crate) fn largest(buf: &ViewBuffer) -> Option<usize> {
    let mut max: Option<usize> = None;
    let mut fold = |m: Option<usize>| max = max.max(m);
    // The maximum of the values, not of references to them: that one stays
    // scalar, at three times the cost of the table read it guards.
    match buf.dtype() {
        DType::U8 => crate::core::map::for_each_run::<u8>(buf, |run| {
            fold(run.iter().copied().max().map(usize::from))
        }),
        DType::U16 => crate::core::map::for_each_run::<u16>(buf, |run| {
            fold(run.iter().copied().max().map(usize::from))
        }),
        _ => {}
    }
    max
}

/// A palette's pixels: for each value of a u8/u16 buffer, in row-major
/// order, its row of `k` entries of `rows`, read where the buffer lies.
/// `LutOp::validate` admits u8 and u16 input; a run of any other dtype panics
/// in `for_each_run`.
pub(crate) fn palette<D: Copy>(buf: &ViewBuffer, rows: &[D], k: usize) -> Vec<D> {
    let mut out: Vec<D> = Vec::with_capacity(buf.shape().iter().product::<usize>() * k);
    let mut read = |v: usize| out.extend_from_slice(&rows[v * k..(v + 1) * k]);
    if buf.dtype() == DType::U8 {
        crate::core::map::for_each_run::<u8>(buf, |run| {
            run.iter().for_each(|&v| read(usize::from(v)))
        })
    } else {
        crate::core::map::for_each_run::<u16>(buf, |run| {
            run.iter().for_each(|&v| read(usize::from(v)))
        })
    }
    out
}
