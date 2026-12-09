//! `adjust_brightness` is `scale` then a `clamp` to the input dtype's own
//! value range (`DType::value_range_max`): bit for bit the two ops run one
//! after the other, on every dtype. For u8 that pair is `scale` then
//! `clamp(0, 255)`, what the Python builder wrote before this was an op, so
//! this is also the proof that u8 results did not change — over all 256
//! values.

use view_buffer::{ComputeOp, DType, ViewBuffer, ViewDto, ViewExpr};

const DTYPES: [DType; 10] = [
    DType::U8,
    DType::I8,
    DType::U16,
    DType::I16,
    DType::U32,
    DType::I32,
    DType::U64,
    DType::I64,
    DType::F32,
    DType::F64,
];
const FACTORS: [f64; 9] = [0.0, 0.3, 0.5, 1.0, 1.2, 1.5, 2.0, 3.7, -1.0];

/// Every u8 value, then values across the wider ranges, negatives, and
/// fractions inside [0, 1] for the floats; saturated into `dtype`.
fn samples(dtype: DType) -> ViewBuffer {
    let mut values: Vec<f64> = (0..=255).map(f64::from).collect();
    values.extend([
        256.0, 1000.0, 30000.0, 40000.0, 65535.0, 1e6, 3e9, 5e9, 1e19, -1.0, -100.0, -40000.0,
        0.25, 0.5, 0.8, 0.999,
    ]);
    let n = values.len();
    ViewBuffer::from_vec_with_shape(values, vec![n]).cast_to(dtype)
}

fn run(buf: &ViewBuffer, ops: &[ComputeOp]) -> ViewBuffer {
    ops.iter()
        .fold(ViewExpr::new_source(buf.clone()), |e, op| {
            e.apply_op(ViewDto::Compute(op.clone()))
        })
        .plan()
        .execute()
}

/// A result's dtype and its values' bits (every dtype here widens to f64
/// exactly, except the 64-bit integers, which no result is stored in).
fn bits(buf: &ViewBuffer) -> (DType, Vec<u64>) {
    assert!(!matches!(buf.dtype(), DType::U64 | DType::I64));
    let wide = buf.cast_to(DType::F64).to_contiguous();
    let values = wide.as_slice::<f64>().iter().map(|v| v.to_bits());
    (buf.dtype(), values.collect())
}

#[test]
fn brightness_is_scale_then_a_clamp_to_the_dtypes_range() {
    for dtype in DTYPES {
        let buf = samples(dtype);
        let max = dtype.value_range_max();
        for factor in FACTORS {
            let brightness = ComputeOp::AdjustBrightness { factor };
            let scale = ComputeOp::Scale { factor };
            let clamp = ComputeOp::Clamp { min: 0.0, max };
            let got = bits(&run(&buf, &[brightness]));
            // The pair as one fused chain, and each op run on its own.
            let fused = bits(&run(&buf, &[scale.clone(), clamp.clone()]));
            let apart = bits(&run(&run(&buf, &[scale]), &[clamp]));
            assert_eq!(got, fused, "{dtype:?} x {factor}: fused pair");
            assert_eq!(got, apart, "{dtype:?} x {factor}: one op at a time");
        }
    }
}

/// The chain `preserve_dtype=True` builds: the op, then a cast back.
#[test]
fn brightness_cast_back_is_the_pair_cast_back() {
    for dtype in [DType::U8, DType::U16, DType::I16, DType::F32] {
        let buf = samples(dtype);
        let max = dtype.value_range_max();
        for factor in FACTORS {
            let cast = ComputeOp::Cast { dtype };
            let got = run(
                &buf,
                &[ComputeOp::AdjustBrightness { factor }, cast.clone()],
            );
            let want = run(
                &buf,
                &[
                    ComputeOp::Scale { factor },
                    ComputeOp::Clamp { min: 0.0, max },
                    cast,
                ],
            );
            assert_eq!(got.dtype(), dtype);
            assert_eq!(bits(&got), bits(&want), "{dtype:?} x {factor}");
        }
    }
}

/// The ranges themselves, so the test above cannot pass on a shared mistake:
/// a u16 image saturates at 65535, an i16 at 32767 (and at 0 below), a float
/// at 1.
#[test]
fn brightness_saturates_at_each_dtypes_own_range() {
    let bright = |buf: ViewBuffer| {
        let out = run(&buf, &[ComputeOp::AdjustBrightness { factor: 1.5 }]);
        let wide = out.cast_to(DType::F64).to_contiguous();
        (out.dtype(), wide.as_slice::<f64>().to_vec())
    };
    assert_eq!(
        bright(ViewBuffer::from_vec(vec![0u16, 200, 1000, 40000, 65535])),
        (DType::F32, vec![0.0, 300.0, 1500.0, 60000.0, 65535.0])
    );
    assert_eq!(
        bright(ViewBuffer::from_vec(vec![-100i16, 200, 20000, 30000])),
        (DType::F32, vec![0.0, 300.0, 30000.0, 32767.0])
    );
    assert_eq!(
        bright(ViewBuffer::from_vec(vec![0.0f32, 0.25, 0.5, 0.8, 1.0])),
        (DType::F32, vec![0.0, 0.375, 0.75, 1.0, 1.0])
    );
    assert_eq!(
        bright(ViewBuffer::from_vec(vec![0u32, 3_000_000_000, 100])),
        (DType::F64, vec![0.0, 4_294_967_295.0, 150.0])
    );
    assert_eq!(
        bright(ViewBuffer::from_vec(vec![0u8, 100, 200, 255])),
        (DType::F32, vec![0.0, 150.0, 255.0, 255.0])
    );
}
