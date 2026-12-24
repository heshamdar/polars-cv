//! Where an element falls against a float boundary, exactly.
//!
//! **The one comparison of a pixel against a float boundary** — a
//! `threshold`, a histogram edge. Rounding an integer pixel to `f64` to
//! compare it answers for a neighbour above 2**53 (`2**53 + 3` rounds to the
//! edge `2**53 + 4`), so an integer is compared exactly instead: `p > t` iff
//! `p > floor(t)`, `p >= t` iff `p >= ceil(t)`, and every integer dtype fits
//! `i128`. A float compares in `f64`, which holds both float dtypes exactly.

/// A boundary `t`, with the integer cuts that decide it for an integer
/// element, computed once per boundary.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cut {
    t: f64,
    /// `floor(t)`, saturated to ±2**100: `p > t` iff `p > floor`.
    floor: i128,
    /// `ceil(t)`, saturated to ±2**100: `p >= t` iff `p >= ceil`.
    ceil: i128,
}

impl Cut {
    pub(crate) fn of(t: f64) -> Self {
        // Beyond ±2**100 no integer dtype reaches, so a saturated cut decides
        // the same; NaN orders against nothing, so it is above everything.
        const BOUND: f64 = 1.2676506002282294e30; // 2**100
        let saturate = |v: f64| {
            if v.is_nan() || v >= BOUND {
                BOUND as i128
            } else if v <= -BOUND {
                -(BOUND as i128)
            } else {
                v as i128
            }
        };
        Cut {
            t,
            floor: saturate(t.floor()),
            ceil: saturate(t.ceil()),
        }
    }
}

/// An element type compared against a [`Cut`]: exact for every dtype. A NaN
/// element is neither above nor at any boundary.
pub(crate) trait AgainstCut: Copy {
    /// `self > t`.
    fn above(self, cut: &Cut) -> bool;
    /// `self >= t`.
    fn reaches(self, cut: &Cut) -> bool;
    /// The least value above `t`, or that reaches it: `x` is past the
    /// boundary iff `x >= first`, one comparison of two elements. `None` when
    /// no value of the type is.
    fn first_above(cut: &Cut) -> Option<Self>;
    fn first_reaching(cut: &Cut) -> Option<Self>;
    /// The greatest value that is not above `t`: `x` is above it iff
    /// `x > last`, one comparison of two elements. `None` when every value of
    /// the type is above `t`.
    fn last_within(cut: &Cut) -> Option<Self>;
}

macro_rules! against_cut_int {
    ($($t:ty),+) => {$(
        impl AgainstCut for $t {
            #[inline(always)]
            fn above(self, cut: &Cut) -> bool {
                i128::from(self) > cut.floor
            }
            #[inline(always)]
            fn reaches(self, cut: &Cut) -> bool {
                i128::from(self) >= cut.ceil
            }
            fn first_above(cut: &Cut) -> Option<Self> {
                <$t>::try_from((cut.floor + 1).max(i128::from(<$t>::MIN))).ok()
            }
            fn first_reaching(cut: &Cut) -> Option<Self> {
                <$t>::try_from(cut.ceil.max(i128::from(<$t>::MIN))).ok()
            }
            fn last_within(cut: &Cut) -> Option<Self> {
                <$t>::try_from(cut.floor.min(i128::from(<$t>::MAX))).ok()
            }
        }
    )+};
}
against_cut_int!(u8, i8, u16, i16, u32, i32, u64, i64);

macro_rules! against_cut_float {
    ($($t:ty),+) => {$(
        impl AgainstCut for $t {
            #[inline(always)]
            fn above(self, cut: &Cut) -> bool {
                f64::from(self) > cut.t
            }
            #[inline(always)]
            fn reaches(self, cut: &Cut) -> bool {
                f64::from(self) >= cut.t
            }
            fn first_above(cut: &Cut) -> Option<Self> {
                let near = cut.t as $t;
                let first = if near.above(cut) { near } else { near.next_up() };
                first.above(cut).then_some(first)
            }
            fn first_reaching(cut: &Cut) -> Option<Self> {
                let near = cut.t as $t;
                let first = if near.reaches(cut) { near } else { near.next_up() };
                first.reaches(cut).then_some(first)
            }
            fn last_within(cut: &Cut) -> Option<Self> {
                // A NaN is itself: nothing is above it either.
                let near = cut.t as $t;
                Some(if near.above(cut) { near.next_down() } else { near })
            }
        }
    )+};
}
against_cut_float!(f32, f64);

#[cfg(test)]
mod tests {
    use super::*;

    /// Every integer is compared exactly, where its f64 rounding is not:
    /// 2**53 + 3 rounds to 2**53 + 4 but is below it.
    #[test]
    fn an_integer_is_compared_exactly() {
        let e = Cut::of(9_007_199_254_740_996.0); // 2**53 + 4
        let below = 9_007_199_254_740_995u64;
        assert!(!below.reaches(&e) && !below.above(&e));
        assert!((below + 1).reaches(&e) && !(below + 1).above(&e));
        assert!((below + 2).above(&e));
        let half = Cut::of(2.5);
        assert!(!2i8.reaches(&half) && 3i8.reaches(&half) && 3i8.above(&half));
        assert!(!(-3i8).reaches(&Cut::of(-2.5)) && (-2i8).above(&Cut::of(-2.5)));
    }

    /// The first value past a boundary is past it, and the one before is not;
    /// there is none exactly when the type's greatest value is not past it.
    /// The last value within it is the one before the first above, and there
    /// is none exactly when the type's least value is above.
    #[test]
    fn the_first_value_past_a_boundary() {
        fn check<T: AgainstCut + PartialOrd + std::fmt::Debug>(
            [least, greatest]: [T; 2],
            before: impl Fn(T) -> Option<T>,
        ) {
            let near = [
                0.0,
                1e-50,
                1.0,
                1.0 + f64::EPSILON,
                2.5,
                127.0,
                254.5,
                255.0,
                65535.0,
            ];
            let far = [
                2f64.powi(53) + 4.0,
                2f64.powi(64),
                3.5e38,
                1e300,
                f64::INFINITY,
            ];
            for t in near
                .iter()
                .chain(&far)
                .flat_map(|&t| [t, -t])
                .chain([f64::NAN])
            {
                let cut = Cut::of(t);
                let last = T::last_within(&cut);
                assert_eq!(last.is_none(), least.above(&cut), "{t}");
                if let Some(last) = last {
                    assert!(!last.above(&cut), "{t}: {last:?}");
                    let above = T::first_above(&cut);
                    assert!(
                        above.is_none_or(|x| before(x) == Some(last)),
                        "{t}: {last:?}"
                    );
                    for x in [least, greatest, last].into_iter().chain(above) {
                        assert_eq!(x > last, x.above(&cut), "{t}: {x:?}");
                    }
                }
                for (first, past) in [
                    (T::first_above(&cut), T::above as fn(T, &Cut) -> bool),
                    (T::first_reaching(&cut), T::reaches),
                ] {
                    assert_eq!(first.is_some(), past(greatest, &cut), "{t}");
                    if let Some(first) = first {
                        assert!(past(first, &cut), "{t}: {first:?}");
                        assert!(
                            !before(first).is_some_and(|x| past(x, &cut)),
                            "{t}: {first:?}"
                        );
                    }
                }
            }
        }
        check([0, u8::MAX], |x| x.checked_sub(1));
        check([i8::MIN, i8::MAX], |x| x.checked_sub(1));
        check([0, u16::MAX], |x| x.checked_sub(1));
        check([i64::MIN, i64::MAX], |x| x.checked_sub(1));
        check([0, u64::MAX], |x| x.checked_sub(1));
        check([f32::NEG_INFINITY, f32::INFINITY], |x| {
            (x > f32::NEG_INFINITY).then(|| x.next_down())
        });
        check([f64::NEG_INFINITY, f64::INFINITY], |x| {
            (x > f64::NEG_INFINITY).then(|| x.next_down())
        });
    }

    /// Infinite and NaN boundaries, and boundaries beyond every dtype.
    #[test]
    fn non_finite_and_far_boundaries() {
        for p in [i64::MIN, 0, i64::MAX] {
            assert!(p.above(&Cut::of(f64::NEG_INFINITY)) && p.reaches(&Cut::of(-1e300)));
            assert!(!p.reaches(&Cut::of(f64::INFINITY)) && !p.above(&Cut::of(1e300)));
            assert!(!p.reaches(&Cut::of(f64::NAN)) && !p.above(&Cut::of(f64::NAN)));
        }
        assert!(u64::MAX.reaches(&Cut::of(u64::MAX as f64 - 4096.0)));
        assert!(!u64::MAX.reaches(&Cut::of(18_446_744_073_709_551_616.0))); // 2**64
        assert!(f64::INFINITY.reaches(&Cut::of(f64::INFINITY)));
        assert!(!f64::NAN.reaches(&Cut::of(0.0)) && !f64::NAN.above(&Cut::of(0.0)));
    }
}
