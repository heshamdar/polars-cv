//! The NaN ordering rule every op that orders values reads.

use std::cmp::Ordering;

/// Whether `b` displaces `a` as the running extreme in direction `want`
/// (`Greater` for a maximum, `Less` for a minimum).
///
/// **The one NaN ordering rule** (numpy's `maximum`/`minimum`/`max`/`argmax`):
/// a NaN — the one value unordered against itself — is absorbing, the first
/// met being kept (so an arg-reduction reports its index); otherwise only a
/// strictly better value displaces, so a tie keeps the incumbent. Every op
/// that orders values reads it, through [`maximum`]/[`minimum`] or directly,
/// rather than a comparison of its own: each used to decide with `>`/`<` or
/// `f32::max`, and the answer depended on which side the NaN sat.
#[inline(always)]
pub(crate) fn displaces<T: PartialOrd>(a: &T, b: &T, want: Ordering) -> bool {
    // Two comparisons and no branch, which a loop over it vectorises. Against
    // a NaN `b`, `keeps` is false, so the NaN displaces.
    let keeps = match want {
        Ordering::Less => b >= a,
        Ordering::Equal | Ordering::Greater => b <= a,
    };
    #[allow(clippy::eq_op)]
    let is_nan = a != a;
    !is_nan & !keeps
}

/// The extreme of non-empty `values` in direction `want`, as folding them
/// with [`maximum`]/[`minimum`] gives it, value and bits: the first NaN if
/// there is one, else the first value equal to the extreme (which of `-0.0`
/// and `0.0` came first).
///
/// The fold decides one value at a time, each on the one before. This keeps
/// several running extremes side by side with a plain comparison, which a
/// compiler turns into vector compares, and settles the two cases where
/// that differs from the fold afterwards: a NaN (noted as it passes, then
/// found) and a zero extreme (the first zero is found).
pub(crate) fn extreme<T: PartialOrd + Copy + Default>(values: &[T], want: Ordering) -> T {
    // One copy of the loop per direction, each with its comparison fixed.
    match want {
        Ordering::Less => extreme_by(values, |x, than| x < than),
        Ordering::Equal | Ordering::Greater => extreme_by(values, |x, than| x > than),
    }
}

#[inline(always)]
fn extreme_by<T: PartialOrd + Copy + Default>(values: &[T], better: impl Fn(T, T) -> bool) -> T {
    const LANES: usize = 16;
    #[allow(clippy::eq_op)]
    let is_nan = |x: T| x != x;
    let mut best = [values[0]; LANES];
    let mut nan = false;
    let (chunks, rest) = values.as_chunks::<LANES>();
    for chunk in chunks {
        for (best, &x) in best.iter_mut().zip(chunk) {
            nan |= is_nan(x);
            if better(x, *best) {
                *best = x;
            }
        }
    }
    let mut found = best[0];
    for &x in best[1..].iter().chain(rest) {
        nan |= is_nan(x);
        if better(x, found) {
            found = x;
        }
    }
    if nan {
        return values.iter().copied().find(|&x| is_nan(x)).unwrap_or(found);
    }
    if found == T::default() {
        return values
            .iter()
            .copied()
            .find(|&x| x == found)
            .unwrap_or(found);
    }
    found
}

/// The larger of `a` and `b`, NaN if either is ([`displaces`]).
#[inline(always)]
pub(crate) fn maximum<T: PartialOrd + Copy>(a: T, b: T) -> T {
    if displaces(&a, &b, Ordering::Greater) {
        b
    } else {
        a
    }
}

/// The smaller of `a` and `b`, NaN if either is ([`displaces`]).
#[inline(always)]
pub(crate) fn minimum<T: PartialOrd + Copy>(a: T, b: T) -> T {
    if displaces(&a, &b, Ordering::Less) {
        b
    } else {
        a
    }
}

#[cfg(test)]
mod extreme_tests {
    use super::*;

    /// A generator of awkward values: NaNs of several payloads, both zeros,
    /// infinities, repeats.
    fn values(seed: u64, len: usize, specials: bool) -> Vec<f64> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state >> 33
        };
        (0..len)
            .map(|_| match (specials, next() % 12) {
                (true, 0) => f64::from_bits(0x7ff8_0000_0000_0000 | (next() % 5)),
                (true, 1) => f64::from_bits(0xfff8_0000_0000_0001),
                (_, 2) => 0.0,
                (_, 3) => -0.0,
                (true, 4) => f64::INFINITY,
                (true, 5) => f64::NEG_INFINITY,
                _ => (next() % 9) as f64 - 4.0,
            })
            .collect()
    }

    /// The rule word for word, on every pair of awkward values.
    #[test]
    fn a_value_displaces_only_by_the_rule() {
        fn rule(a: f64, b: f64, want: Ordering) -> bool {
            !a.is_nan() && (b.is_nan() || b.partial_cmp(&a) == Some(want))
        }
        let values = [
            f64::NAN,
            -f64::NAN,
            f64::NEG_INFINITY,
            -1.0,
            -0.0,
            0.0,
            1.0,
            f64::INFINITY,
        ];
        for a in values {
            for b in values {
                for want in [Ordering::Less, Ordering::Greater] {
                    assert_eq!(
                        displaces(&a, &b, want),
                        rule(a, b, want),
                        "{a} {b} {want:?}"
                    );
                    let (a, b) = (a as f32, b as f32);
                    let wide = rule(a.into(), b.into(), want);
                    assert_eq!(displaces(&a, &b, want), wide, "{a} {b} {want:?}");
                }
            }
        }
    }

    #[test]
    fn the_extreme_is_the_folds_value_and_bits() {
        let mut nans = 0;
        let mut zeros = 0;
        for seed in 0..4000u64 {
            let len = 1 + (seed as usize * 7) % 70;
            let wide = values(seed, len, seed % 3 != 0);
            let narrow: Vec<f32> = wide.iter().map(|&x| x as f32).collect();
            let ints: Vec<i16> = wide
                .iter()
                .map(|&x| if x.is_finite() { x as i16 } else { 7 })
                .collect();
            for want in [Ordering::Less, Ordering::Greater] {
                let fold64 = match want {
                    Ordering::Less => wide.iter().copied().fold(wide[0], minimum),
                    Ordering::Equal | Ordering::Greater => {
                        wide.iter().copied().fold(wide[0], maximum)
                    }
                };
                let fold32 = match want {
                    Ordering::Less => narrow.iter().copied().fold(narrow[0], minimum),
                    Ordering::Equal | Ordering::Greater => {
                        narrow.iter().copied().fold(narrow[0], maximum)
                    }
                };
                let fold16 = match want {
                    Ordering::Less => ints.iter().copied().fold(ints[0], minimum),
                    Ordering::Equal | Ordering::Greater => {
                        ints.iter().copied().fold(ints[0], maximum)
                    }
                };
                assert_eq!(extreme(&wide, want).to_bits(), fold64.to_bits(), "{wide:?}");
                assert_eq!(
                    extreme(&narrow, want).to_bits(),
                    fold32.to_bits(),
                    "{narrow:?}"
                );
                assert_eq!(extreme(&ints, want), fold16);
                nans += usize::from(fold64.is_nan());
                zeros += usize::from(fold64 == 0.0);
            }
        }
        assert!(
            nans > 500 && zeros > 100,
            "{nans} NaN and {zeros} zero extremes"
        );
    }

    /// Zeros of both signs past the first lanes: the fold keeps the first
    /// met, which is not the first lane's.
    #[test]
    fn a_zero_extreme_is_the_first_zero_met() {
        let mut signs = [0usize; 2];
        for seed in 0..2000u64 {
            let len = 17 + (seed as usize * 5) % 60;
            let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state % 5
            };
            for (other, want) in [(3.0f32, Ordering::Less), (-3.0, Ordering::Greater)] {
                let values: Vec<f32> = (0..len)
                    .map(|_| match next() {
                        0 => 0.0,
                        1 => -0.0,
                        _ => other,
                    })
                    .collect();
                let fold = match want {
                    Ordering::Less => values.iter().copied().fold(values[0], minimum),
                    Ordering::Equal | Ordering::Greater => {
                        values.iter().copied().fold(values[0], maximum)
                    }
                };
                assert_eq!(
                    extreme(&values, want).to_bits(),
                    fold.to_bits(),
                    "{values:?}"
                );
                if fold == 0.0 {
                    signs[usize::from(fold.is_sign_negative())] += 1;
                }
            }
        }
        assert!(signs[0] > 500 && signs[1] > 500, "{signs:?}");
    }
}
