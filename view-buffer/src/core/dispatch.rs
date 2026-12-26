//! Runtime CPU dispatch: **the one way a kernel gets a wider instruction set.**
//!
//! Published wheels are built for the x86-64 baseline (SSE2), where much of
//! the engine's arithmetic cannot vectorise: `f32::round` is a `roundf`
//! libcall per element, and the saturating float→int conversions stay
//! scalar. A kernel written as a [`SimdKernel`] and run through [`dispatch`]
//! is compiled twice — as written, and with AVX2 (and BMI2: [`has_avx2`]) enabled
//! for its whole body — and the AVX2 build runs when the CPU has it.
//!
//! The whole body, not an inner loop: dispatching per row-sized loop measured
//! *slower* than baseline, and a closure is a separate function that
//! does not inherit its caller's target features. So a kernel's
//! [`run`](SimdKernel::run) must be `#[inline(always)]` and must not hand its
//! loops to a non-inlined callee (a `thread_local!` `with` closure, say).
//!
//! **Only AVX2 is enabled, never FMA.** Rust never contracts `a * b + c`
//! into a fused multiply-add on its own, so both builds perform the same IEEE
//! operations and the outputs are bit-identical, a NaN's sign and payload
//! aside: which of two NaNs an operation returns is the order the compiler
//! gave its operands. That is not left as a
//! promise: in a debug build every dispatched call on an AVX2 machine also
//! runs the portable build (on a helper thread, see `run_portable_aside`;
//! [`dispatch_into`] runs it in the same memory first) and asserts the two
//! outputs are byte-identical.
//! Every test that reaches a kernel through the engine (Rust or Python, which
//! runs the debug extension) therefore checks it, on whatever input it used.
//! The check is meaningful where the portable build is baseline code — CI and
//! the published-wheel flags (`RUSTFLAGS=""`); the local dev config builds
//! everything for `x86-64-v3`, where the two builds coincide.

use std::mem::MaybeUninit;

use crate::core::buffer::ViewBuffer;
use crate::core::dtype::{DType, ViewType};

/// A kernel [`dispatch`] can compile for AVX2.
///
/// `Clone + Send` so a debug build can run it a second time on a helper
/// thread; kernels hold slices and scalars, so the clone is a copy of a few
/// words.
pub(crate) trait SimdKernel: Clone + Send {
    /// What the kernel produces; compared byte-for-byte in debug builds.
    type Output: KernelOutput + Send;

    /// The kernel's whole body. Implementations must be `#[inline(always)]`
    /// so the body is compiled into each dispatched build.
    fn run(self) -> Self::Output;
}

/// A kernel told which of its builds is running, so that the AVX2 one can name
/// instructions the compiler does not find in portable code (a byte shuffle by
/// a table). [`dispatch`] runs it under [`SimdKernel`]'s rules; every
/// `SimdKernel` is one that need not know.
pub(crate) trait IntrinsicKernel: Clone + Send {
    /// As [`SimdKernel::Output`].
    type Output: KernelOutput + Send;

    /// The kernel's whole body, `#[inline(always)]`.
    ///
    /// # Safety
    /// With `AVX2`, the CPU must support AVX2.
    unsafe fn run_build<const AVX2: bool>(self) -> Self::Output;
}

/// Whether the CPU has what the AVX2 build is compiled for: AVX2, and the bit
/// instructions that came with it, whose shifts by a variable count take one
/// operation, not three (a third of what an entropy coder does). Every CPU with
/// AVX2 but a few early ones of VIA has them.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("lzcnt")
}

/// Whether that build is one with instructions to name: AVX2's, or any on
/// aarch64, whose baseline has NEON.
#[inline(always)]
pub(crate) const fn has_intrinsics(avx2: bool) -> bool {
    avx2 || cfg!(target_arch = "aarch64")
}

impl<K: SimdKernel> IntrinsicKernel for K {
    type Output = K::Output;

    #[inline(always)]
    unsafe fn run_build<const AVX2: bool>(self) -> K::Output {
        self.run()
    }
}

/// A kernel output's bytes and dtype, for the debug parity check.
pub(crate) trait KernelOutput {
    #[cfg_attr(
        not(any(test, all(debug_assertions, target_arch = "x86_64"))),
        expect(
            dead_code,
            reason = "only the debug parity check reads a kernel's bytes, and it \
                      runs only where there is an AVX2 build to compare"
        )
    )]
    fn output_bytes(&self) -> &[u8];
    #[cfg_attr(
        not(any(test, all(debug_assertions, target_arch = "x86_64"))),
        expect(dead_code, reason = "as `output_bytes`")
    )]
    fn output_dtype(&self) -> DType;
}

impl<T: ViewType> KernelOutput for Vec<T> {
    fn output_bytes(&self) -> &[u8] {
        self.as_slice().output_bytes()
    }
    fn output_dtype(&self) -> DType {
        T::DTYPE
    }
}

impl<T: ViewType, const N: usize> KernelOutput for [T; N] {
    fn output_bytes(&self) -> &[u8] {
        self.as_slice().output_bytes()
    }
    fn output_dtype(&self) -> DType {
        T::DTYPE
    }
}

impl<T: ViewType> KernelOutput for [T] {
    fn output_dtype(&self) -> DType {
        T::DTYPE
    }
    fn output_bytes(&self) -> &[u8] {
        // SAFETY: every `ViewType` is a plain numeric type with no padding,
        // so its elements are readable as `size_of::<T>()` bytes each.
        unsafe {
            std::slice::from_raw_parts(self.as_ptr().cast::<u8>(), std::mem::size_of_val(self))
        }
    }
}

impl KernelOutput for ViewBuffer {
    fn output_dtype(&self) -> DType {
        self.dtype()
    }
    fn output_bytes(&self) -> &[u8] {
        assert!(
            self.layout_facts().is_contiguous(),
            "a kernel's output buffer is freshly allocated and contiguous"
        );
        let (ptr, shape, _, dtype) = self.as_raw_parts();
        let len = shape.iter().product::<usize>() * dtype.size_of();
        // SAFETY: a contiguous view's elements are `len` packed bytes from
        // its data pointer.
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

/// Run `kernel`: its AVX2 build when the CPU supports AVX2, else as written.
#[inline]
pub(crate) fn dispatch<K: IntrinsicKernel>(kernel: K) -> K::Output {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            #[cfg(debug_assertions)]
            let check = kernel.clone();
            // SAFETY: calling a `#[target_feature]` function is sound only on a
            // CPU with those features (the instructions would otherwise be
            // illegal). [`has_avx2`] is std's runtime check of exactly these
            // (CPUID, plus the OS having enabled the AVX register state), and
            // it returned true just above on this thread's CPU. The function's
            // other obligations are the kernel's own, as in the portable build.
            let out = unsafe { run_avx2(kernel) };
            #[cfg(debug_assertions)]
            {
                let portable = run_portable_aside(check);
                assert_bit_identical(&portable, &out);
                drop_aside(portable);
            }
            return out;
        }
    }
    // SAFETY: the portable build asks nothing of the CPU.
    unsafe { kernel.run_build::<false>() }
}

/// The portable build of `kernel`, run on a scoped helper thread for the
/// debug parity check.
///
/// On its own thread so the check's allocations are invisible to the
/// per-thread allocation accounting the copy-count guards read (e.g.
/// `polars-cv`'s `scalar_ops_run_in_place_on_an_owned_buffer`): those guards
/// pin what the production path allocates, and a diagnostic second run is not
/// part of it. A panic in the portable build is re-raised here.
#[cfg(all(debug_assertions, target_arch = "x86_64"))]
fn run_portable_aside<K: IntrinsicKernel>(kernel: K) -> K::Output {
    // SAFETY: the portable build asks nothing of the CPU.
    let portable = move || unsafe { kernel.run_build::<false>() };
    std::thread::scope(|scope| scope.spawn(portable).join())
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

/// Free `value`, made on a helper thread by the debug parity check, on a
/// helper thread too.
///
/// Polars counts the bytes allocated through its allocator (the plugin's
/// global allocator relays to it) in per-thread batches published past a
/// threshold, and a thread's unpublished batch dies with it. A small buffer
/// made on a helper thread is therefore never counted; freed on the calling
/// thread it was, so each check pushed polars' count below the truth until
/// its out-of-core engine saw no memory to spill (`test_allocator.py`).
/// Freed aside, it is either counted both ways or neither.
#[cfg(all(debug_assertions, target_arch = "x86_64"))]
fn drop_aside<T: Send>(value: T) {
    std::thread::scope(|scope| scope.spawn(move || drop(value)).join())
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
}

/// A kernel that rewrites a slice in place, for [`dispatch_mut`].
///
/// The in-place counterpart of [`SimdKernel`], under the same rules: the
/// whole body in an `#[inline(always)]` [`run_mut`](Self::run_mut), AVX2
/// only.
pub(crate) trait SimdKernelMut<T: ViewType>: Sync {
    fn run_mut(&self, data: &mut [T]);
}

/// Run `kernel` over `data` in place: its AVX2 build when the CPU supports
/// AVX2, else as written. In a debug build the portable build also runs, on a
/// copy made on a helper thread (outside this thread's allocation
/// accounting), and the two results must be byte-identical.
#[inline]
pub(crate) fn dispatch_mut<T: ViewType, K: SimdKernelMut<T>>(kernel: &K, data: &mut [T]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            #[cfg(debug_assertions)]
            let portable = {
                let input: &[T] = data;
                std::thread::scope(|scope| {
                    scope
                        .spawn(|| {
                            let mut copy = input.to_vec();
                            kernel.run_mut(&mut copy);
                            copy
                        })
                        .join()
                })
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            };
            // SAFETY: calling a `#[target_feature]` function is sound only on a
            // CPU with those features (the instructions would otherwise be
            // illegal). [`has_avx2`] is std's runtime check of exactly these
            // (CPUID, plus the OS having enabled the AVX register state), and
            // it returned true just above on this thread's CPU. The function's
            // other obligations are the kernel's own, as in the portable build.
            unsafe { run_mut_avx2(kernel, data) };
            #[cfg(debug_assertions)]
            {
                assert_bit_identical(portable.as_slice(), &*data);
                drop_aside(portable);
            }
            return;
        }
    }
    kernel.run_mut(data)
}

/// A kernel that fills memory its caller provides (a row's place in a
/// column, a new buffer's spare capacity), for [`dispatch_into`].
///
/// The counterpart of [`SimdKernel`] for an output that is not the kernel's
/// to allocate, under the same rules: the whole body in an
/// `#[inline(always)]` [`run_into`](Self::run_into), AVX2 only.
///
/// # Safety
/// [`run_into`](Self::run_into) must initialise every byte of `dst`: the
/// debug parity check reads them all, and callers mark them initialised.
pub(crate) unsafe trait SimdKernelInto {
    fn run_into(&self, dst: &mut [MaybeUninit<u8>]);
}

/// Run `kernel` into `dst`: its AVX2 build when the CPU supports AVX2, else
/// as written. In a debug build the portable build runs first, and the two
/// must leave the same bytes in `dst`.
#[inline]
pub(crate) fn dispatch_into<K: SimdKernelInto>(kernel: &K, dst: &mut [MaybeUninit<u8>]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            let run = |dst: &mut [MaybeUninit<u8>]| {
                // SAFETY: calling a `#[target_feature]` function is sound only
                // on a CPU with those features (the instructions would
                // otherwise be illegal). [`has_avx2`] is std's runtime check of
                // exactly these (CPUID, plus the OS having enabled the AVX
                // register state), and it returned true just above on this
                // thread's CPU. The function's other obligations are the
                // kernel's own, as in the portable build.
                unsafe { run_into_avx2(kernel, dst) }
            };
            #[cfg(debug_assertions)]
            assert_same_bytes_into(kernel, run, dst);
            #[cfg(not(debug_assertions))]
            run(dst);
            return;
        }
    }
    kernel.run_into(dst)
}

/// [`SimdKernelInto::run_into`] compiled with AVX2 enabled.
///
/// # Safety
/// The caller must have checked [`has_avx2`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn run_into_avx2<K: SimdKernelInto>(kernel: &K, dst: &mut [MaybeUninit<u8>]) {
    #[cfg(test)]
    tests::AVX2_RUNS.with(|n| n.set(n.get() + 1));
    kernel.run_into(dst)
}

/// [`SimdKernelMut::run_mut`] compiled with AVX2 enabled.
///
/// # Safety
/// The caller must have checked [`has_avx2`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn run_mut_avx2<T: ViewType, K: SimdKernelMut<T>>(kernel: &K, data: &mut [T]) {
    #[cfg(test)]
    tests::AVX2_RUNS.with(|n| n.set(n.get() + 1));
    kernel.run_mut(data)
}

/// [`IntrinsicKernel::run_build`] compiled with AVX2 enabled.
///
/// # Safety
/// The caller must have checked [`has_avx2`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn run_avx2<K: IntrinsicKernel>(kernel: K) -> K::Output {
    #[cfg(test)]
    tests::AVX2_RUNS.with(|n| n.set(n.get() + 1));
    // SAFETY: the caller has checked that the CPU supports AVX2.
    unsafe { kernel.run_build::<true>() }
}

/// Whether two outputs hold the same values: the same bytes, or in a float
/// one a NaN each.
#[cfg(any(test, all(debug_assertions, target_arch = "x86_64")))]
fn same_values<O: KernelOutput + ?Sized>(a: &O, b: &O) -> bool {
    let (x, y) = (a.output_bytes(), b.output_bytes());
    fn or_nans<const N: usize>(x: &[u8], y: &[u8], is_nan: fn([u8; N]) -> bool) -> bool {
        let pairs = x.as_chunks::<N>().0.iter().zip(y.as_chunks::<N>().0);
        x.len() == y.len() && { pairs }.all(|(&x, &y)| x == y || (is_nan(x) && is_nan(y)))
    }
    x == y
        || match a.output_dtype() {
            DType::F32 => or_nans(x, y, |v| f32::from_ne_bytes(v).is_nan()),
            DType::F64 => or_nans(x, y, |v| f64::from_ne_bytes(v).is_nan()),
            _ => false,
        }
}

/// Panic unless the two builds of a kernel produced the same values (only
/// x86_64 has a second build; the tests hold the check itself everywhere).
#[cfg(any(test, all(debug_assertions, target_arch = "x86_64")))]
fn assert_bit_identical<O: KernelOutput + ?Sized>(portable: &O, dispatched: &O) {
    if !same_values(portable, dispatched) {
        let (a, b) = (portable.output_bytes(), dispatched.output_bytes());
        let first = a.iter().zip(b).position(|(x, y)| x != y);
        panic!(
            "internal error: a dispatched kernel's AVX2 build disagrees with its portable \
             build ({} vs {} bytes, first difference at byte {:?}). The AVX2 build must \
             perform the same operations; was FMA or a reassociation introduced?",
            a.len(),
            b.len(),
            first
        );
    }
}

/// Fill `dst` with `kernel`'s portable build, then with `wide`, its AVX2 one,
/// and panic unless both left the same bytes.
///
/// One after the other in the caller's memory, compared by a hash, so that
/// the check allocates nothing: a sink's per-thread allocation accounting
/// (the copy-count guards) sees what the production path allocates. The bytes
/// are inverted in between, so a byte `wide` leaves out is a difference.
#[cfg(any(test, all(debug_assertions, target_arch = "x86_64")))]
fn assert_same_bytes_into<K: SimdKernelInto>(
    kernel: &K,
    wide: impl FnOnce(&mut [MaybeUninit<u8>]),
    dst: &mut [MaybeUninit<u8>],
) {
    use std::hash::Hasher;
    let hash = |dst: &mut [MaybeUninit<u8>]| {
        // SAFETY: `run_into` has initialised every byte (`SimdKernelInto`).
        let bytes = unsafe { std::slice::from_raw_parts(dst.as_ptr().cast::<u8>(), dst.len()) };
        let mut hasher = std::hash::DefaultHasher::new();
        hasher.write(bytes);
        hasher.finish()
    };
    kernel.run_into(dst);
    let portable = hash(dst);
    for byte in dst.iter_mut() {
        // SAFETY: as above, initialised by `run_into`.
        byte.write(!unsafe { byte.assume_init() });
    }
    wide(dst);
    assert!(
        hash(dst) == portable,
        "internal error: a dispatched kernel's AVX2 build disagrees with its portable build \
         over {} bytes. The AVX2 build must write the same bytes, all of them.",
        dst.len()
    );
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::cell::Cell;

    thread_local! {
        /// AVX2 builds run on this thread, so a test can see the dispatch
        /// actually took the wide path.
        pub(crate) static AVX2_RUNS: Cell<usize> = const { Cell::new(0) };
    }

    #[derive(Clone)]
    struct Doubled<'a>(&'a [f32]);

    impl SimdKernel for Doubled<'_> {
        type Output = Vec<f32>;
        #[inline(always)]
        fn run(self) -> Vec<f32> {
            self.0.iter().map(|&x| x * 2.0 + 1.0).collect()
        }
    }

    #[test]
    fn dispatch_takes_the_avx2_build_when_the_cpu_has_it() {
        let input: Vec<f32> = (0..37).map(|i| i as f32 * 0.37).collect();
        #[cfg(target_arch = "x86_64")]
        let before = AVX2_RUNS.with(Cell::get);
        let out = dispatch(Doubled(&input));
        let expected: Vec<f32> = input.iter().map(|&x| x * 2.0 + 1.0).collect();
        assert_eq!(out, expected);
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            assert_eq!(
                AVX2_RUNS.with(Cell::get),
                before + 1,
                "the AVX2 build did not run"
            );
        }
    }

    #[derive(Clone)]
    struct ToldItsBuild;

    impl IntrinsicKernel for ToldItsBuild {
        type Output = [u8; 1];
        #[inline(always)]
        unsafe fn run_build<const AVX2: bool>(self) -> [u8; 1] {
            [u8::from(AVX2)]
        }
    }

    #[test]
    fn a_kernel_is_told_which_build_is_running() {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: the CPU supports AVX2.
            assert_eq!(unsafe { run_avx2(ToldItsBuild) }, [1]);
            return;
        }
        assert_eq!(dispatch(ToldItsBuild), [0]);
    }

    struct Halve;

    impl SimdKernelMut<f32> for Halve {
        #[inline(always)]
        fn run_mut(&self, data: &mut [f32]) {
            for x in data.iter_mut() {
                *x *= 0.5;
            }
        }
    }

    #[test]
    fn dispatch_mut_rewrites_in_place_through_the_avx2_build() {
        let mut data: Vec<f32> = (0..41).map(|i| i as f32).collect();
        #[cfg(target_arch = "x86_64")]
        let before = AVX2_RUNS.with(Cell::get);
        dispatch_mut(&Halve, &mut data);
        let expected: Vec<f32> = (0..41).map(|i| i as f32 * 0.5).collect();
        assert_eq!(data, expected);
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            assert_eq!(
                AVX2_RUNS.with(Cell::get),
                before + 1,
                "the AVX2 build did not run"
            );
        }
    }

    struct Reversed<'a>(&'a [u8]);

    // SAFETY: writes one byte of `dst` per byte of the input, which the test
    // makes as long.
    unsafe impl SimdKernelInto for Reversed<'_> {
        #[inline(always)]
        fn run_into(&self, dst: &mut [MaybeUninit<u8>]) {
            for (d, &x) in dst.iter_mut().zip(self.0.iter().rev()) {
                d.write(x);
            }
        }
    }

    #[test]
    fn dispatch_into_fills_the_callers_memory_through_the_avx2_build() {
        let input: Vec<u8> = (0..41).collect();
        let mut out = [MaybeUninit::<u8>::uninit(); 41];
        #[cfg(target_arch = "x86_64")]
        let before = AVX2_RUNS.with(Cell::get);
        dispatch_into(&Reversed(&input), &mut out);
        let expected: Vec<u8> = (0..41).rev().collect();
        // SAFETY: the kernel wrote all 41 bytes.
        assert_eq!(out.map(|x| unsafe { x.assume_init() }), expected[..]);
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            assert_eq!(
                AVX2_RUNS.with(Cell::get),
                before + 1,
                "the AVX2 build did not run"
            );
        }
    }

    #[test]
    fn the_parity_check_of_dispatch_into_rejects_a_byte_that_differs_or_is_left_out() {
        let input: Vec<u8> = (0..41).collect();
        let kernel = Reversed(&input);
        let check = |wide: &dyn Fn(&mut [MaybeUninit<u8>])| {
            let mut dst = [MaybeUninit::<u8>::uninit(); 41];
            let run = || assert_same_bytes_into(&kernel, wide, &mut dst);
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).is_ok()
        };
        assert!(check(&|dst| kernel.run_into(dst)));
        let differs = |dst: &mut [MaybeUninit<u8>]| {
            kernel.run_into(dst);
            dst[40].write(1);
        };
        assert!(!check(&differs), "a differing byte passed");
        let leaves_out = |dst: &mut [MaybeUninit<u8>]| {
            for (d, &x) in dst.iter_mut().zip(input.iter().rev()).skip(1) {
                d.write(x);
            }
        };
        assert!(!check(&leaves_out), "an unwritten byte passed");
    }

    #[test]
    #[should_panic(expected = "disagrees with its portable build")]
    fn the_parity_check_rejects_outputs_that_differ() {
        assert_bit_identical(&vec![1.0f32, 2.0, 3.0], &vec![1.0f32, 2.0, 3.0000002]);
    }

    #[test]
    fn the_parity_check_compares_bits_not_values() {
        // -0.0 == 0.0 as values, but a kernel that flips a sign bit changed
        // its output.
        let result =
            std::panic::catch_unwind(|| assert_bit_identical(&vec![0.0f32], &vec![-0.0f32]));
        assert!(result.is_err(), "-0.0 and 0.0 differ in their bits");
    }

    /// Which of two NaNs a sum keeps is the compiler's choice; that it is one
    /// is not.
    #[test]
    fn the_parity_check_takes_any_nan_for_another() {
        assert_bit_identical(&vec![1.0f32, f32::NAN], &vec![1.0f32, -f32::NAN]);
        assert_bit_identical(&vec![f64::NAN, 1.0], &vec![-f64::NAN, 1.0]);
        for other in [vec![1.0f32, 2.0], vec![2.0, f32::NAN], vec![1.0]] {
            assert!(!same_values(&vec![1.0f32, f32::NAN], &other), "{other:?}");
        }
        // The bits of a NaN are a value like any other in an integer.
        let bits = [f32::NAN, -f32::NAN].map(|x| vec![x.to_bits()]);
        assert!(!same_values(&bits[0], &bits[1]));
    }
}
