//! Allocator-contract soundness of ViewBuffer's owned byte storage.
//!
//! Kernel outputs are built as `Vec<T>` and stored as raw bytes. The
//! storage must deallocate with the same `Layout` (size AND alignment)
//! the allocation was created with; rebuilding a `Vec<u8>` (align 1)
//! over a `Vec<f32>`/`Vec<f64>` allocation and dropping it is undefined
//! behavior per the allocator contract. These tests are ordinary
//! roundtrips in a normal build, but under Miri
//! (`cargo +nightly miri test --test it alignment_soundness::`) they fail on
//! the mismatched dealloc.

use view_buffer::{DType, ViewBuffer};

#[test]
fn from_vec_f32_drops_with_original_alignment() {
    let buf = ViewBuffer::from_vec(vec![1.0f32, 2.0, 3.0, 4.0]);
    assert_eq!(buf.dtype(), DType::F32);
    assert_eq!(buf.to_contiguous().as_slice::<f32>(), &[1.0, 2.0, 3.0, 4.0]);
    drop(buf);
}

#[test]
fn from_vec_with_shape_f64_drops_with_original_alignment() {
    let buf = ViewBuffer::from_vec_with_shape(vec![1.0f64, 2.0, 3.0, 4.0], vec![2, 2]);
    assert_eq!(buf.dtype(), DType::F64);
    drop(buf);
}

#[test]
fn from_vec_u16_clone_and_drop() {
    let buf = ViewBuffer::from_vec(vec![1u16, 2, 3]);
    let clone = buf.clone();
    drop(buf);
    assert_eq!(clone.to_contiguous().as_slice::<u16>(), &[1, 2, 3]);
}

#[test]
fn from_slice_aligned_keeps_custom_alignment() {
    let data: Vec<f32> = (0..64).map(|i| i as f32).collect();
    let buf = ViewBuffer::from_slice_aligned(&data, 64);
    assert_eq!(buf.shape(), &[64]);
    // The allocation really is 64-byte aligned (SIMD contract).
    // SAFETY: only the address is read, never the pointee; `buf` is an F32 buffer.
    assert_eq!(unsafe { buf.as_ptr::<f32>() } as usize % 64, 0);
    assert_eq!(buf.to_contiguous().as_slice::<f32>(), &data[..]);
}

#[test]
fn empty_typed_vec_is_sound() {
    let buf = ViewBuffer::from_vec(Vec::<f64>::new());
    assert_eq!(buf.shape(), &[0]);
    drop(buf);
}

#[test]
fn owned_bytes_roundtrip_still_works() {
    let buf = ViewBuffer::from_vec(vec![1u8, 2, 3, 4]);
    let owned = buf.try_into_owned_bytes().expect("sole-owner u8 unwrap");
    assert_eq!(owned, vec![1, 2, 3, 4]);
}

/// A packed copy of a view is allocated as its dtype's element type, so the
/// typed reads of it (`as_slice`, row reads, in-place writes) are aligned by
/// the allocation's own contract, not by what the allocator happens to
/// return for bytes. Under Miri a byte allocation here is reported.
#[test]
fn a_packed_copy_of_a_view_is_aligned_for_its_dtype() {
    for dtype in [DType::U16, DType::F32, DType::F64, DType::I64] {
        let base = ViewBuffer::from_vec_with_shape((0..35u8).collect::<Vec<_>>(), vec![5, 7])
            .cast_to(dtype);
        // A transpose has no packed rows: both copies below are `packed()`.
        let view = base.permute(&[1, 0]);
        for packed in [view.to_dense_rows(), view.compact()] {
            assert!(packed.is_aligned(dtype.size_of()), "{dtype:?}");
            assert_eq!(
                packed.cast_to(DType::F64).as_slice::<f64>(),
                view.to_contiguous().cast_to(DType::F64).as_slice::<f64>()
            );
        }
    }
}

/// Every safe constructor over a polars buffer refuses a view a typed read
/// could not be made of, instead of building it: the `unsafe` reads rely on
/// "layouts are validated when built".
#[cfg(feature = "polars_interop")]
mod polars_constructors {
    use polars_buffer::Buffer;
    use view_buffer::{DType, ViewBuffer};

    /// 64 bytes, and the first offset into them that is 1 past a 4-byte
    /// boundary.
    fn bytes_and_odd_offset() -> (Buffer<u8>, usize) {
        let buffer = Buffer::from((0..64u8).collect::<Vec<_>>());
        let addr = buffer.as_slice().as_ptr() as usize;
        let odd = (0..4).find(|o| (addr + o) % 4 == 1).unwrap();
        (buffer, odd)
    }

    fn refused(build: impl FnOnce() -> ViewBuffer) -> String {
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(build))
            .expect_err("the view was built");
        panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap()
    }

    #[test]
    fn a_misaligned_view_is_refused() {
        let (buffer, odd) = bytes_and_odd_offset();
        let b = buffer.clone();
        let message = refused(move || ViewBuffer::from_polars_buffer(b, odd, vec![4], DType::F32));
        assert!(message.contains("not aligned"), "{message}");
        let b = buffer.clone();
        let message = refused(move || {
            ViewBuffer::from_polars_buffer_slice(b, odd, 16, vec![2, 2], DType::F32)
        });
        assert!(message.contains("not aligned"), "{message}");
        let b = buffer.clone();
        let message = refused(move || {
            ViewBuffer::from_polars_buffer_slice_with_strides(
                b,
                odd,
                16,
                vec![2, 2],
                vec![8, 4],
                DType::F32,
            )
        });
        assert!(message.contains("not aligned"), "{message}");
        // Bytes have no alignment, and a view of nothing reads nothing.
        let view = ViewBuffer::from_polars_buffer(buffer.clone(), odd, vec![4], DType::U8);
        assert_eq!(view.to_contiguous().as_slice::<u8>().len(), 4);
        let empty = ViewBuffer::from_polars_buffer(buffer, odd, vec![0], DType::F32);
        assert!(empty.as_slice::<f32>().is_empty());
    }

    #[test]
    fn a_size_that_overflows_is_refused() {
        let (buffer, _) = bytes_and_odd_offset();
        // 2^62 * 2^62 elements wraps to 0 bytes: unchecked, it "fits".
        let huge = vec![1usize << 62, 1 << 62];
        let (b, shape) = (buffer.clone(), huge.clone());
        let message = refused(move || ViewBuffer::from_polars_buffer(b, 0, shape, DType::U8));
        assert!(message.contains("too large"), "{message}");
        let (b, shape) = (buffer.clone(), huge);
        let message =
            refused(move || ViewBuffer::from_polars_buffer_slice(b, 0, 0, shape, DType::U8));
        assert!(message.contains("too large"), "{message}");
        let message =
            refused(move || ViewBuffer::from_polars_buffer(buffer, usize::MAX, vec![2], DType::U8));
        assert!(message.contains("too small"), "{message}");
    }

    #[test]
    fn strides_that_leave_the_slice_are_refused() {
        let (buffer, _) = bytes_and_odd_offset();
        let build = |shape: Vec<usize>, strides: Vec<isize>| {
            let b = buffer.clone();
            refused(move || {
                ViewBuffer::from_polars_buffer_slice_with_strides(
                    b,
                    8,
                    16,
                    shape,
                    strides,
                    DType::U8,
                )
            })
        };
        // Past the 16-byte slice, though inside the 64-byte buffer.
        assert!(build(vec![4, 4], vec![8, 1]).contains("past the end"));
        // Below its first byte.
        assert!(build(vec![4, 4], vec![-4, 1]).contains("below the start"));
        // Not whole elements.
        let b = buffer.clone();
        let message = refused(move || {
            ViewBuffer::from_polars_buffer_slice_with_strides(
                b,
                8,
                16,
                vec![2],
                vec![3],
                DType::U16,
            )
        });
        assert!(message.contains("whole number"), "{message}");
        // What the slice does hold is built, and read where it lies.
        let view = ViewBuffer::from_polars_buffer_slice_with_strides(
            buffer.clone(),
            8,
            16,
            vec![2, 4],
            vec![8, 2],
            DType::U8,
        );
        assert_eq!(
            view.to_contiguous().as_slice::<u8>(),
            &[8, 10, 12, 14, 16, 18, 20, 22]
        );
    }
}
