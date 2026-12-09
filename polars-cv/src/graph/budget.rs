//! The allocation budget an op's output is held to, checked before the op
//! runs.
//!
//! An op sized by a parameter (`resize(height=pl.col("h"))`, `pad`, a
//! rasterized canvas) allocates what it is told, and a failed allocation
//! aborts the process: no error reaches Python. So the size is refused here,
//! as the row's error, from the shape the op's own rule gives for the row's
//! inputs.
//!
//! The limit is the one an image decode is held to
//! (`ImageAdapter::within_decode_budget`), and it applies to an output of
//! more elements than the op was given: an op over data that already exists
//! (a cast, an elementwise op on a large array) is not refused for the
//! array's size.

use view_buffer::ops::shape_rule::{known_dims, Dim, OpShape};
use view_buffer::{DType, ImageAdapter, OutputDTypeRule};

/// Refuse an output of `shape` and `dtype` from an op given `given` elements,
/// when it is larger than its input and over the budget.
pub(crate) fn check_output(shape: &[usize], dtype: DType, given: usize) -> Result<(), String> {
    let elements = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
    if elements.is_some_and(|n| n <= given) {
        return Ok(());
    }
    let bytes = elements.and_then(|n| n.checked_mul(dtype.size_of()));
    if bytes.is_some_and(|b| ImageAdapter::within_decode_budget(b as u64)) {
        return Ok(());
    }
    let size = match bytes {
        Some(bytes) => format!("{bytes} bytes"),
        None => "more bytes than can be addressed".to_string(),
    };
    Err(format!(
        "the output, shape {shape:?} of {}, would take {size}: over the memory limit for \
         one op's output (the limit an image decode is held to)",
        dtype.numpy_name()
    ))
}

/// [`check_output`] for an op with these rules over inputs of `shapes` and
/// `dtypes`. A size the rule leaves to the data (a selection's length, a
/// stack's count) is not known before the op runs and is not checked here.
pub(crate) fn check_op(
    shape: &OpShape,
    dtype: OutputDTypeRule,
    shapes: &[&[usize]],
    dtypes: &[DType],
) -> Result<(), String> {
    let known: Vec<Vec<Dim>> = shapes.iter().map(|s| known_dims(s)).collect();
    let known: Vec<&[Dim]> = known.iter().map(Vec::as_slice).collect();
    let Some(out) = shape.dims(&known) else {
        return Ok(());
    };
    let Some(out) = out.into_iter().map(Dim::known).collect::<Option<Vec<_>>>() else {
        return Ok(());
    };
    // An op with no buffer input (a rasterized canvas) has an output dtype
    // only where its rule fixes one.
    let dtype = match (dtype, dtypes.first()) {
        (rule, Some(&input)) => rule.resolve(input),
        (OutputDTypeRule::Fixed(dtype), None) => dtype,
        (_, None) => return Ok(()),
    };
    check_output(&out, dtype, elements(shapes))
}

/// How many elements buffers of `shapes` hold together.
pub(crate) fn elements(shapes: &[&[usize]]) -> usize {
    shapes.iter().map(|s| s.iter().product::<usize>()).sum()
}

#[cfg(test)]
mod tests {
    use super::{check_op, check_output};
    use view_buffer::ops::shape_rule::{OpShape, Sym};
    use view_buffer::{DType, OutputDTypeRule};

    /// 576 MB of u8, over the limit.
    const BIG: [usize; 3] = [12_000, 12_000, 4];

    #[test]
    fn an_output_of_no_more_elements_than_its_input_is_never_refused() {
        let given = BIG.iter().product();
        // The same elements (an elementwise op), wider ones (a cast: 4.6 GB
        // of f64), fewer (a crop).
        assert_eq!(check_output(&BIG, DType::U8, given), Ok(()));
        assert_eq!(check_output(&BIG, DType::F64, given), Ok(()));
        assert_eq!(check_output(&[2, 2, 4], DType::U8, given), Ok(()));
    }

    #[test]
    fn a_larger_output_is_held_to_the_limit() {
        // Within it: 300 MB from a small input.
        assert_eq!(check_output(&[10_000, 10_000, 3], DType::U8, 48), Ok(()));
        // Over it, by one more element than the op was given.
        let given: usize = BIG.iter().product();
        let grown = [12_000, 12_000, 4, 2];
        let err = check_output(&grown, DType::U8, given).unwrap_err();
        assert!(err.contains("would take 1152000000 bytes"), "{err}");
        // A size no `usize` counts is refused, not wrapped.
        let err = check_output(&[usize::MAX, 3], DType::U8, 48).unwrap_err();
        assert!(err.contains("more bytes than can be addressed"), "{err}");
    }

    #[test]
    fn a_size_the_rule_leaves_to_the_data_is_not_checked_before_it_is_known() {
        let per_row = OpShape::Fixed(vec![Sym::PerRow]);
        let rule = || OutputDTypeRule::PreserveInput;
        assert_eq!(check_op(&per_row, rule(), &[&[4, 4]], &[DType::U8]), Ok(()));
        assert_eq!(
            check_op(&OpShape::Dynamic, rule(), &[&[4, 4]], &[DType::U8]),
            Ok(())
        );
    }
}
