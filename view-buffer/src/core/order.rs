//! The place of a value in its type's order: **the one mapping between an
//! element and an integer that orders as it does.**
//!
//! A percentile and a rank filter select by it, and an 8- or 16-bit element is
//! counted ([`crate::kernels::counts`]) and looked up in a table by it.

use num_traits::PrimInt;

use crate::core::dtype::ViewType;

/// An element type whose values are in one total order: the numbers', with
/// `-0.0` before `0.0` and the NaNs outside the infinities (`total_cmp`'s).
pub(crate) trait Ranked: ViewType {
    /// An integer per value, in the values' order: an integer moved to the
    /// key's range, a float's bits rearranged. Comparing two is one
    /// instruction, where `total_cmp` is several. Signed past 8 bits: SSE2
    /// has a signed 16-bit min and max and no unsigned ones.
    type Key: PrimInt + Send + Sync;
    /// How many values the type has, for a table with an entry for each;
    /// `usize::MAX`, more than any table holds, for the 32- and 64-bit types.
    const DOMAIN: usize;
    fn key(self) -> Self::Key;
    fn of_key(key: Self::Key) -> Self;
    /// How many of the type's values come before this one: below
    /// [`DOMAIN`](Self::DOMAIN), and so an index into such a table.
    fn rank(self) -> usize;
    fn of_rank(rank: usize) -> Self;
}

const fn domain(bytes: usize) -> usize {
    if bytes <= 2 {
        1 << (8 * bytes)
    } else {
        usize::MAX
    }
}

macro_rules! ranked_int {
    ($($t:ty, $key:ty, $bits:ty;)+) => {$(
        impl Ranked for $t {
            type Key = $key;
            const DOMAIN: usize = domain(size_of::<$t>());
            #[inline(always)]
            fn key(self) -> $key {
                // The rank, counted from the key type's least value.
                (self.wrapping_sub(<$t>::MIN) as $key).wrapping_add(<$key>::MIN)
            }
            #[inline(always)]
            fn of_key(key: $key) -> $t {
                (key.wrapping_sub(<$key>::MIN) as $t).wrapping_add(<$t>::MIN)
            }
            #[inline(always)]
            fn rank(self) -> usize {
                self.wrapping_sub(<$t>::MIN) as $bits as usize
            }
            #[inline(always)]
            fn of_rank(rank: usize) -> $t {
                (rank as $bits as $t).wrapping_add(<$t>::MIN)
            }
        }
    )+};
}
ranked_int! {
    u8, u8, u8; i8, u8, u8;
    u16, i16, u16; i16, i16, u16;
    u32, i32, u32; i32, i32, u32;
    u64, i64, u64; i64, i64, u64;
}

macro_rules! ranked_float {
    ($($t:ty, $key:ty, $bits:ty;)+) => {$(
        impl Ranked for $t {
            type Key = $key;
            const DOMAIN: usize = domain(size_of::<$t>());
            #[inline(always)]
            fn key(self) -> $key {
                // Larger magnitudes are larger bits; under a sign bit they
                // are smaller values, so every other bit flips.
                let bits = self.to_bits() as $key;
                bits ^ ((bits >> (<$key>::BITS - 1)) as $bits >> 1) as $key
            }
            #[inline(always)]
            fn of_key(key: $key) -> $t {
                // Its own inverse: the sign bit stays.
                <$t>::from_bits(<$t>::from_bits(key as $bits).key() as $bits)
            }
            #[inline(always)]
            fn rank(self) -> usize {
                self.key().rank()
            }
            #[inline(always)]
            fn of_rank(rank: usize) -> $t {
                Self::of_key(<$key>::of_rank(rank))
            }
        }
    )+};
}
ranked_float! { f32, i32, u32; f64, i64, u64; }

#[cfg(test)]
mod tests {
    use super::*;

    /// Every 8- and 16-bit value, in order, is its own rank.
    #[test]
    fn the_small_types_ranks_count_their_values_in_order() {
        fn check<T: Ranked + PartialOrd>(least: T, greatest: T) {
            let values: Vec<T> = (0..T::DOMAIN).map(T::of_rank).collect();
            assert!(values.windows(2).all(|w| w[0] < w[1]));
            assert!(values[0] == least && values[T::DOMAIN - 1] == greatest);
            assert!(values.windows(2).all(|w| w[0].key() < w[1].key()));
            for (rank, &x) in values.iter().enumerate() {
                assert_eq!(x.rank(), rank);
                assert!(T::of_key(x.key()) == x);
            }
        }
        check(u8::MIN, u8::MAX);
        check(i8::MIN, i8::MAX);
        check(u16::MIN, u16::MAX);
        check(i16::MIN, i16::MAX);
    }

    /// A wider integer's keys order as it does, and give it back.
    #[test]
    fn a_wide_integers_key_orders_as_it_does() {
        fn check<T: Ranked + Ord + std::fmt::Debug>(values: &[T]) {
            for a in values {
                assert_eq!(T::of_key(a.key()), *a);
                for b in values {
                    assert_eq!(a.key().cmp(&b.key()), a.cmp(b), "{a:?} {b:?}");
                }
            }
        }
        check(&[0, 1, i32::MAX as u32, 1 << 31, u32::MAX]);
        check(&[i32::MIN, -1, 0, 1, i32::MAX]);
        check(&[0, 1, i64::MAX as u64, 1 << 63, u64::MAX]);
        check(&[i64::MIN, -1, 0, 1, i64::MAX]);
    }

    /// A float's keys order as `total_cmp` does, and give its bits back.
    #[test]
    fn a_floats_key_orders_as_total_cmp() {
        let values = [
            -f64::NAN,
            f64::NEG_INFINITY,
            f64::MIN,
            -1.5,
            -f64::MIN_POSITIVE,
            -5e-324,
            -0.0,
            0.0,
            5e-324,
            1.0,
            1.0 + f64::EPSILON,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
        ];
        for a in values {
            assert_eq!(f64::of_key(a.key()).to_bits(), a.to_bits());
            let narrow = a as f32;
            assert_eq!(f32::of_key(narrow.key()).to_bits(), narrow.to_bits());
            for b in values {
                assert_eq!(a.key().cmp(&b.key()), a.total_cmp(&b), "{a} {b}");
                assert_eq!(
                    narrow.key().cmp(&(b as f32).key()),
                    narrow.total_cmp(&(b as f32)),
                    "{a} {b} as f32"
                );
            }
        }
    }
}
