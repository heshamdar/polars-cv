//! Kernel micro-benchmarks: the engine's hot per-image kernels, timed through
//! the public API the plugin itself uses (`ViewExpr` → plan → execute, and
//! `ImageAdapter` for the codecs).
//!
//! These are the gate for a kernel change: compare its kernels here, base vs
//! head, before the end-to-end regression harness runs. Run it twice to see
//! what runtime CPU dispatch buys over the wheels' baseline target:
//!
//! ```text
//! scripts/with-pyo3-env.sh cargo bench -p view-buffer --all-features --bench kernels
//! RUSTFLAGS="-C target-cpu=x86-64" scripts/with-pyo3-env.sh cargo bench ...   # wheel baseline
//! ```
//!
//! (`.cargo/config.toml` builds locally for `x86-64-v3`; the published wheels
//! clear that, so the plain `x86-64` run is what users get.)
//!
//! Every input is freshly owned per iteration (`iter_batched`), as a decoded
//! image reaching the engine is, so in-place paths are measured as they run.

use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion};
use std::hint::black_box;
use std::time::Duration;
use view_buffer::execution::ExecutionPlan;
use view_buffer::ops::filter::{BorderMode, ConvolveOp};
use view_buffer::ops::histogram::{HistogramOp, HistogramOutput};
use view_buffer::ops::reduction::{Percent, Reduction, ReductionOp};
use view_buffer::ops::scalar::{FusedKernel, ScalarOp};
use view_buffer::ops::{LutOp, PadMode};
use view_buffer::{
    apply_channel_merge, apply_channel_swap, BinaryOp, ChromaResolution, ColorConvertOp,
    ColorSpace, ComputeOp, DType, FilterType, Footprint, ImageAdapter, ImageOp, ImageOpKind,
    InterpolationType, NormalizeMethod, ViewBuffer, ViewDto, ViewExpr,
};

const SIZES: [usize; 3] = [256, 512, 1024];

/// A deterministic `[size, size, channels]` u8 image: a gradient with noise,
/// so codecs see realistic (neither trivial nor incompressible) content.
fn image_u8(size: usize, channels: usize) -> Vec<u8> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut out = Vec::with_capacity(size * size * channels);
    for y in 0..size {
        for x in 0..size {
            for c in 0..channels {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let noise = ((state >> 59) as usize) & 0xF;
                out.push((((x + y + 37 * c) * 255) / (2 * size) + noise).min(255) as u8);
            }
        }
    }
    out
}

/// [`image_u8`] with every other block of it inverted, so there are outlines
/// for an edge detector to find.
fn blocks_u8(size: usize, channels: usize) -> Vec<u8> {
    let mut out = image_u8(size, channels);
    for (i, v) in out.iter_mut().enumerate() {
        let (y, x) = (i / channels / size, i / channels % size);
        if (x / 37 + y / 53) % 2 == 0 {
            *v = 255 - *v;
        }
    }
    out
}

fn owned_u8(data: &[u8], size: usize, channels: usize) -> ViewBuffer {
    ViewBuffer::from_vec_with_shape(data.to_vec(), vec![size, size, channels])
}

fn owned_f32(data: &[u8], size: usize, channels: usize) -> ViewBuffer {
    let v: Vec<f32> = data.iter().map(|&x| f32::from(x) * 1.003 - 0.4).collect();
    ViewBuffer::from_vec_with_shape(v, vec![size, size, channels])
}

/// Time `run` on a fresh input from `make` at every size.
fn bench_sizes(
    c: &mut Criterion,
    name: &str,
    make: impl Fn(usize) -> ViewBuffer,
    run: impl Fn(ViewBuffer) -> ViewBuffer,
) {
    let mut group = c.benchmark_group(name);
    for size in SIZES {
        group.bench_with_input(BenchmarkId::from_parameter(size), &size, |b, &size| {
            let input = make(size);
            b.iter_batched(
                || input.clone().to_contiguous_owned(),
                |buf| black_box(run(buf)),
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

/// A deep copy, so each iteration's input has a single owner.
trait OwnedCopy {
    fn to_contiguous_owned(self) -> ViewBuffer;
}

impl OwnedCopy for ViewBuffer {
    fn to_contiguous_owned(self) -> ViewBuffer {
        macro_rules! copy {
            ($t:ty) => {
                ViewBuffer::from_vec_with_shape(
                    self.as_slice::<$t>().to_vec(),
                    self.shape().to_vec(),
                )
            };
        }
        match self.dtype() {
            DType::U8 => copy!(u8),
            DType::U16 => copy!(u16),
            DType::F32 => copy!(f32),
            other => panic!("bench inputs are u8, u16 or f32, not {other:?}"),
        }
    }
}

/// Run `build` on `buf` as the plugin's executor does: plan from a clone,
/// drop it, and execute with the source moved in, so a kernel that may write
/// its input in place (the buffer's sole owner) does.
fn exec(
    buf: ViewBuffer,
    build: impl Fn(&std::sync::Arc<ViewExpr>) -> std::sync::Arc<ViewExpr>,
) -> ViewBuffer {
    let steps = build(&ViewExpr::new_source(buf.clone())).plan().steps;
    ExecutionPlan { source: buf, steps }.execute()
}

fn color_kernels(c: &mut Criterion) {
    let rgb = |s| owned_u8(&image_u8(s, 3), s, 3);
    let gray = |s| owned_u8(&image_u8(s, 1), s, 1);

    bench_sizes(c, "grayscale_u8_rgb", rgb, |b| exec(b, |e| e.grayscale()));
    bench_sizes(
        c,
        "grayscale_f32_rgb",
        |s| owned_f32(&image_u8(s, 3), s, 3),
        |b| exec(b, |e| e.grayscale()),
    );
    bench_sizes(c, "threshold_u8", gray, |b| exec(b, |e| e.threshold(128.0)));
    // A strided (cropped) input: the non-contiguous threshold path.
    bench_sizes(c, "threshold_u8_cropped", gray, |b| {
        let s = b.shape()[0];
        exec(b, |e| {
            e.crop(vec![1, 1, 0], vec![s - 1, s - 1, 1])
                .threshold(128.0)
        })
    });
}

/// `convert_color` from RGB to `to`.
fn convert_from_rgb(to: ColorSpace) -> ViewDto {
    ViewDto::Color(ColorConvertOp {
        from_space: ColorSpace::Rgb,
        to_space: to,
    })
}

fn color_convert_kernels(c: &mut Criterion) {
    let rgb = |s| owned_u8(&image_u8(s, 3), s, 3);
    let rgb_f32 = |s| owned_f32(&image_u8(s, 3), s, 3);
    bench_sizes(c, "convert_rgb_to_hsv_u8", rgb, |b| {
        exec(b, |e| e.apply_op(convert_from_rgb(ColorSpace::Hsv)))
    });
    bench_sizes(c, "convert_hsv_to_rgb_u8", rgb, |b| {
        exec(b, |e| {
            e.apply_op(ViewDto::Color(ColorConvertOp {
                from_space: ColorSpace::Hsv,
                to_space: ColorSpace::Rgb,
            }))
        })
    });
    bench_sizes(c, "convert_rgb_to_hsv_f32", rgb_f32, |b| {
        exec(b, |e| e.apply_op(convert_from_rgb(ColorSpace::Hsv)))
    });
    bench_sizes(c, "convert_rgb_to_lab_u8", rgb, |b| {
        exec(b, |e| e.apply_op(convert_from_rgb(ColorSpace::Lab)))
    });
    // An alpha channel is set aside and put back.
    let rgba = |s| owned_u8(&image_u8(s, 4), s, 4);
    bench_sizes(c, "convert_rgba_to_bgra_u8", rgba, |b| {
        exec(b, |e| e.apply_op(convert_from_rgb(ColorSpace::Bgr)))
    });
    let gray = |s| owned_u8(&image_u8(s, 1), s, 1);
    bench_sizes(c, "convert_gray_to_rgb_u8", gray, |b| {
        exec(b, |e| {
            e.apply_op(ViewDto::Color(ColorConvertOp {
                from_space: ColorSpace::Gray,
                to_space: ColorSpace::Rgb,
            }))
        })
    });
}

fn value_kernels(c: &mut Criterion) {
    let rgb = |s| owned_u8(&image_u8(s, 3), s, 3);
    let rgb_f32 = |s| owned_f32(&image_u8(s, 3), s, 3);

    bench_sizes(c, "cast_f32_to_u8", rgb_f32, |b| {
        exec(b, |e| e.cast(DType::U8))
    });
    bench_sizes(c, "cast_u8_to_f32", rgb, |b| {
        exec(b, |e| e.cast(DType::F32))
    });
    bench_sizes(c, "invert_u8", rgb, |b| exec(b, |e| e.invert()));
    bench_sizes(c, "adjust_gamma_u8", rgb, |b| {
        exec(b, |e| e.adjust_gamma(0.7))
    });
    bench_sizes(c, "normalize_preset_u8_to_f32", rgb, |b| {
        exec(b, |e| {
            e.normalize_preset(
                vec![123.7, 116.3, 103.5],
                vec![58.4, 57.1, 57.4],
                DType::F32,
            )
        })
    });
    bench_sizes(c, "normalize_zscore_u8", rgb, |b| {
        exec(b, |e| e.normalize(NormalizeMethod::ZScore, DType::F32))
    });
    bench_sizes(c, "adjust_contrast_u8", rgb, |b| {
        exec(b, |e| e.adjust_contrast(1.4))
    });
    // A standalone float-promoting op: u8 in, f32 out.
    bench_sizes(c, "scale_u8", rgb, |b| exec(b, |e| e.scale(0.5)));
    // The per-channel float path.
    bench_sizes(c, "normalize_preset_f32", rgb_f32, |b| {
        exec(b, |e| {
            e.normalize_preset(
                vec![123.7, 116.3, 103.5],
                vec![58.4, 57.1, 57.4],
                DType::F32,
            )
        })
    });
    // The usual model input: u8 to 0..1, then an ImageNet-style normalize.
    bench_sizes(c, "scale_normalize_preset_u8", rgb, |b| {
        exec(b, |e| {
            e.scale(1.0 / 255.0).normalize_preset(
                vec![0.485, 0.456, 0.406],
                vec![0.229, 0.224, 0.225],
                DType::F32,
            )
        })
    });
    // A table with an entry per u8 value, over gray: its range check and read.
    let invert = LutOp {
        table: (0..256).map(|v| vec![f64::from(255 - v)]).collect(),
        out_dtype: DType::U8,
    };
    bench_sizes(
        c,
        "apply_lut_u8_gray",
        |s| owned_u8(&image_u8(s, 1), s, 1),
        |b| invert.execute(&b).expect("a row for every value"),
    );
    // cast → scale → clamp → cast back: the fused-kernel path with a
    // float→int output conversion.
    bench_sizes(c, "fused_chain_u8", rgb, |b| {
        let mut k = FusedKernel::new();
        k.push(ScalarOp::Mul(1.2));
        k.push(ScalarOp::Add(-10.0));
        k.push(ScalarOp::Clamp(0.0, 255.0));
        k.out_dtype = DType::U8;
        exec(b, |e| e.fused(k.clone()))
    });
    // The same chain over a solely owned f32 image, written in place.
    bench_sizes(c, "fused_chain_f32", rgb_f32, |b| {
        let mut k = FusedKernel::new();
        k.push(ScalarOp::Mul(1.2));
        k.push(ScalarOp::Add(-10.0));
        k.push(ScalarOp::Clamp(0.0, 255.0));
        exec(b, |e| e.fused(k.clone()))
    });
    bench_sizes(c, "normalize_zscore_f32", rgb_f32, |b| {
        exec(b, |e| e.normalize(NormalizeMethod::ZScore, DType::F32))
    });
    // MinMax: `normalize()`'s default, in most ML preprocessing pipelines.
    bench_sizes(c, "normalize_minmax_u8", rgb, |b| {
        exec(b, |e| e.normalize(NormalizeMethod::MinMax, DType::F32))
    });
    // The same over a view (a crop): the strided extremes and map.
    bench_sizes(c, "normalize_minmax_u8_cropped", rgb, |b| {
        let s = b.shape()[0];
        exec(b, |e| {
            e.crop(vec![1, 1, 0], vec![s - 1, s - 1, 3])
                .normalize(NormalizeMethod::MinMax, DType::F32)
        })
    });
    bench_sizes(c, "normalize_minmax_f32", rgb_f32, |b| {
        exec(b, |e| e.normalize(NormalizeMethod::MinMax, DType::F32))
    });
    // The common model-input chain: resize to 224 (the builder's lanczos3
    // default), then MinMax normalize.
    bench_sizes(c, "resize_lanczos_224_normalize_minmax_u8", rgb, |b| {
        exec(b, |e| {
            e.resize(224, 224, FilterType::Lanczos3)
                .normalize(NormalizeMethod::MinMax, DType::F32)
        })
    });
}

fn layout_kernels(c: &mut Criterion) {
    let rgb = |s| owned_u8(&image_u8(s, 3), s, 3);

    // Channels reordered (RGB to BGR) and planes stacked into pixels.
    bench_sizes(c, "channel_swap_u8", rgb, |b| {
        apply_channel_swap(&b, &[2, 1, 0])
    });
    bench_sizes(
        c,
        "channel_merge_u8",
        |s| owned_u8(&image_u8(s, 1), s, 1),
        |b| apply_channel_merge(&[&b, &b, &b]),
    );
    bench_sizes(
        c,
        "channel_merge_rgb_alpha_f32",
        |s| rgb(s).cast(DType::F32),
        |b| apply_channel_merge(&[&b, &b.slice(&[0, 0, 0], &[b.shape()[0], b.shape()[1], 1])]),
    );

    // View ops are free until something materialises them; these time the
    // materialisation every sink and non-strided kernel pays.
    bench_sizes(c, "materialize_flip_h_u8", rgb, |b| {
        b.flip(&[1]).to_contiguous()
    });
    bench_sizes(c, "materialize_flip_v_u8", rgb, |b| {
        b.flip(&[0]).to_contiguous()
    });
    bench_sizes(c, "materialize_transpose_u8", rgb, |b| {
        b.permute(&[1, 0, 2]).to_contiguous()
    });
    // A rotation by 90°: a transpose walked with a negative row step.
    bench_sizes(c, "materialize_rotate90_u8", rgb, |b| {
        b.permute(&[1, 0, 2]).flip(&[1]).to_contiguous()
    });
    // A transpose's other unit sizes: one byte, and a 12-byte f32 pixel.
    bench_sizes(
        c,
        "materialize_transpose_u8_gray",
        |s| owned_u8(&image_u8(s, 1), s, 1),
        |b| b.permute(&[1, 0, 2]).to_contiguous(),
    );
    bench_sizes(
        c,
        "materialize_transpose_f32",
        |s| owned_f32(&image_u8(s, 3), s, 3),
        |b| b.permute(&[1, 0, 2]).to_contiguous(),
    );
    // The model-input layout change, both ways, and with a flip before it (a
    // random horizontal flip, then the tensor).
    let rgb_f32 = |s| owned_f32(&image_u8(s, 3), s, 3);
    bench_sizes(c, "materialize_hwc_to_chw_u8", rgb, |b| {
        b.permute(&[2, 0, 1]).to_contiguous()
    });
    bench_sizes(c, "materialize_hwc_to_chw_f32", rgb_f32, |b| {
        b.permute(&[2, 0, 1]).to_contiguous()
    });
    bench_sizes(c, "materialize_flip_h_to_chw_u8", rgb, |b| {
        b.flip(&[1]).permute(&[2, 0, 1]).to_contiguous()
    });
    bench_sizes(
        c,
        "materialize_chw_to_hwc_u8",
        |s| ViewBuffer::from_vec_with_shape(image_u8(s, 3), vec![3, s, s]),
        |b| b.permute(&[1, 2, 0]).to_contiguous(),
    );
    bench_sizes(
        c,
        "materialize_transpose_u16_gray",
        |s| {
            let v: Vec<u16> = image_u8(s, 1).iter().map(|&x| u16::from(x) * 257).collect();
            ViewBuffer::from_vec_with_shape(v, vec![s, s, 1])
        },
        |b| b.permute(&[1, 0, 2]).to_contiguous(),
    );
    bench_sizes(
        c,
        "materialize_flip_h_u8_gray",
        |s| owned_u8(&image_u8(s, 1), s, 1),
        |b| b.flip(&[1]).to_contiguous(),
    );
    bench_sizes(c, "materialize_flip_h_f32", rgb_f32, |b| {
        b.flip(&[1]).to_contiguous()
    });
    // A cast of a view: converted straight from its runs, no packed copy.
    bench_sizes(c, "cast_u8_to_f32_flip_h", rgb, |b| {
        exec(b, |e| e.flip(vec![1]).cast(DType::F32))
    });
    // A per-value op on a transposed float view: the engine's strided read.
    bench_sizes(
        c,
        "scale_f32_transposed",
        |s| owned_f32(&image_u8(s, 3), s, 3),
        |b| exec(b, |e| e.transpose(vec![1, 0, 2]).scale(0.5)),
    );
    bench_sizes(c, "grayscale_u8_flip_h", rgb, |b| {
        exec(b, |e| e.flip(vec![1]).grayscale())
    });
    // A vertical flip reaching grayscale: read where it lies.
    bench_sizes(c, "grayscale_u8_flip_v", rgb, |b| {
        exec(b, |e| e.flip(vec![0]).grayscale())
    });
    bench_sizes(c, "grayscale_u8_transpose", rgb, |b| {
        exec(b, |e| e.transpose(vec![1, 0, 2]).grayscale())
    });
    bench_sizes(
        c,
        "grayscale_u16_flip_v",
        |s| {
            let v: Vec<u16> = image_u8(s, 3).iter().map(|&x| u16::from(x) * 257).collect();
            ViewBuffer::from_vec_with_shape(v, vec![s, s, 3])
        },
        |b| exec(b, |e| e.flip(vec![0]).grayscale()),
    );
    // Per-value ops on views: an integer map and a table, into a new buffer.
    bench_sizes(c, "invert_u8_flip_h", rgb, |b| {
        exec(b, |e| e.flip(vec![1]).invert())
    });
    bench_sizes(c, "adjust_gamma_u8_flip_v", rgb, |b| {
        exec(b, |e| e.flip(vec![0]).adjust_gamma(0.7))
    });
    bench_sizes(
        c,
        "threshold_u8_flip_h",
        |s| owned_u8(&image_u8(s, 1), s, 1),
        |b| exec(b, |e| e.flip(vec![1]).threshold(128.0)),
    );
    bench_sizes(c, "resize_224_u8", rgb, |b| {
        exec(b, |e| e.resize(224, 224, FilterType::Triangle))
    });
    bench_sizes(c, "resize_linear_224_u8", rgb, |b| {
        exec(b, |e| e.resize(224, 224, FilterType::Linear))
    });
    bench_sizes(c, "resize_linear_2x_u8", rgb, |b| {
        let s = b.shape()[0] as u32;
        exec(b, |e| e.resize(2 * s, 2 * s, FilterType::Linear))
    });
    bench_sizes(c, "resize_area_224_u8", rgb, |b| {
        exec(b, |e| e.resize(224, 224, FilterType::Area))
    });
    bench_sizes(c, "resize_area_half_u8", rgb, |b| {
        let s = b.shape()[0] as u32;
        exec(b, |e| e.resize(s / 2, s / 2, FilterType::Area))
    });
    // Nearest is the engine's own exact gather, not fir's: down and up.
    bench_sizes(c, "resize_nearest_224_u8", rgb, |b| {
        exec(b, |e| e.resize(224, 224, FilterType::Nearest))
    });
    bench_sizes(c, "resize_nearest_2x_u8", rgb, |b| {
        let s = b.shape()[0] as u32;
        exec(b, |e| e.resize(2 * s, 2 * s, FilterType::Nearest))
    });
    bench_sizes(c, "crop_then_resize_224_u8", rgb, |b| {
        let s = b.shape()[0];
        exec(b, |e| {
            e.crop(vec![s / 8, s / 8, 0], vec![s - s / 8, s - s / 8, 3])
                .resize(224, 224, FilterType::Triangle)
        })
    });
    // The same crop handed to resize already packed: the difference from
    // `crop_then_resize_224_u8` is what packing the view costs.
    bench_sizes(
        c,
        "packed_crop_resize_224_u8",
        |s| {
            rgb(s)
                .slice(&[s / 8, s / 8, 0], &[s - s / 8, s - s / 8, 3])
                .to_contiguous()
        },
        |b| exec(b, |e| e.resize(224, 224, FilterType::Triangle)),
    );
    // A vertical flip reaching resize: against `resize_224_u8`, the pack.
    bench_sizes(c, "flip_v_then_resize_224_u8", rgb, |b| {
        exec(b, |e| {
            e.flip(vec![0]).resize(224, 224, FilterType::Triangle)
        })
    });
}

/// `pad` by 32 pixels a side.
fn pad_32(mode: PadMode) -> ViewDto {
    ViewDto::Image(ImageOp {
        kind: ImageOpKind::Pad {
            top: 32,
            bottom: 32,
            left: 32,
            right: 32,
            value: 0.0,
            mode,
        },
    })
}

fn pad_kernels(c: &mut Criterion) {
    let gray = |s| owned_u8(&image_u8(s, 1), s, 1);
    let rgb = |s| owned_u8(&image_u8(s, 3), s, 3);
    let rgb_f32 = |s| owned_f32(&image_u8(s, 3), s, 3);
    for (name, mode) in [
        ("constant", PadMode::Constant),
        ("edge", PadMode::Edge),
        ("reflect", PadMode::Reflect),
        ("symmetric", PadMode::Symmetric),
    ] {
        bench_sizes(c, &format!("pad_{name}_u8"), rgb, |b| {
            exec(b, |e| e.apply_op(pad_32(mode)))
        });
    }
    bench_sizes(c, "pad_reflect_u8_gray", gray, |b| {
        exec(b, |e| e.apply_op(pad_32(PadMode::Reflect)))
    });
    bench_sizes(c, "pad_reflect_f32", rgb_f32, |b| {
        exec(b, |e| e.apply_op(pad_32(PadMode::Reflect)))
    });
}

fn spatial_kernels(c: &mut Criterion) {
    let rgb = |s| owned_u8(&image_u8(s, 3), s, 3);
    let gray = |s| owned_u8(&image_u8(s, 1), s, 1);

    let gray_f32 = |s| owned_f32(&image_u8(s, 1), s, 1);
    let rgb_f32 = |s| owned_f32(&image_u8(s, 3), s, 3);
    bench_sizes(c, "blur_sigma2_u8_rgb", rgb, |b| exec(b, |e| e.blur(2.0)));
    bench_sizes(c, "blur_sigma2_u8_gray", gray, |b| exec(b, |e| e.blur(2.0)));
    bench_sizes(c, "blur_sigma2_f32_rgb", rgb_f32, |b| {
        exec(b, |e| e.blur(2.0))
    });
    bench_sizes(c, "erode_k3_x1_u8", gray, |b| {
        exec(b, |e| e.erode(3, 1, Footprint::Square))
    });
    bench_sizes(c, "erode_k3_x3_u8", gray, |b| {
        exec(b, |e| e.erode(3, 3, Footprint::Square))
    });
    bench_sizes(c, "dilate_k5_x4_u8", gray, |b| {
        exec(b, |e| e.dilate(5, 4, Footprint::Square))
    });
    bench_sizes(c, "erode_k3_x3_f32", gray_f32, |b| {
        exec(b, |e| e.erode(3, 3, Footprint::Square))
    });
    let gray_u16 = |s| owned_u16(&image_u8(s, 1), s, 1);
    bench_sizes(c, "dilate_k15_u8", gray, |b| {
        exec(b, |e| e.dilate(15, 1, Footprint::Square))
    });
    bench_sizes(c, "dilate_k15_u16", gray_u16, |b| {
        exec(b, |e| e.dilate(15, 1, Footprint::Square))
    });
    bench_sizes(c, "dilate_k15_f32", gray_f32, |b| {
        exec(b, |e| e.dilate(15, 1, Footprint::Square))
    });
    bench_sizes(c, "gradient_k3_u8", gray, |b| {
        exec(b, |e| e.morph_gradient(3, Footprint::Square))
    });
    // Three channels are one row of interleaved elements, three times as long.
    let rgb = |s| owned_u8(&image_u8(s, 3), s, 3);
    bench_sizes(c, "erode_k3_x1_u8_rgb", rgb, |b| {
        exec(b, |e| e.erode(3, 1, Footprint::Square))
    });
    bench_sizes(c, "dilate_k15_u8_rgb", rgb, |b| {
        exec(b, |e| e.dilate(15, 1, Footprint::Square))
    });
    // The disk's cost in its radius: linear since the spans grow
    // incrementally, where one image per half-width made it quadratic.
    bench_sizes(c, "dilate_disk_k15_u8", gray, |b| {
        exec(b, |e| e.dilate(15, 1, Footprint::Disk))
    });
    bench_sizes(c, "dilate_disk_k31_u8", gray, |b| {
        exec(b, |e| e.dilate(31, 1, Footprint::Disk))
    });
    // A square window's median, or another percentile (`q`).
    let gray_u16 = |s| owned_u16(&image_u8(s, 1), s, 1);
    let rank = |side: u32, q: f64| {
        move |b| {
            exec(b, |e| {
                e.apply_op(ViewDto::Image(ImageOp {
                    kind: ImageOpKind::RankFilter {
                        height: side,
                        width: side,
                        q: Percent::new(q).unwrap(),
                        border: BorderMode::Replicate,
                    },
                }))
            })
        }
    };
    // u8 runs in i16, 16-bit input in i32 and every other dtype in f64.
    // Thresholds at the same share of each dtype's range.
    let canny = |scale: f32| {
        move |b| {
            exec(b, |e| {
                e.apply_op(ViewDto::Image(ImageOp {
                    kind: ImageOpKind::Canny {
                        low_threshold: 50.0 * scale,
                        high_threshold: 150.0 * scale,
                    },
                }))
            })
        }
    };
    bench_sizes(c, "median_k3_u8_gray", gray, rank(3, 50.0));
    bench_sizes(c, "median_k3_u8_rgb", rgb, rank(3, 50.0));
    bench_sizes(c, "median_k5_u8_rgb", rgb, rank(5, 50.0));
    bench_sizes(c, "median_k7_u8_gray", gray, rank(7, 50.0));
    bench_sizes(c, "median_k21_u8_gray", gray, rank(21, 50.0));
    // Between two order statistics: an interpolation per pixel.
    bench_sizes(c, "percentile_90_k5_u8_gray", gray, rank(5, 90.0));
    bench_sizes(c, "median_k7_u16_gray", gray_u16, rank(7, 50.0));
    bench_sizes(c, "median_k3_f32_gray", gray_f32, rank(3, 50.0));
    bench_sizes(c, "median_k5_f32_gray", gray_f32, rank(5, 50.0));
    bench_sizes(c, "median_k21_f32_gray", gray_f32, rank(21, 50.0));
    let blocks = |s| owned_u8(&blocks_u8(s, 1), s, 1);
    let blocks_rgb = |s| owned_u8(&blocks_u8(s, 3), s, 3);
    let blocks_f32 = |s| owned_f32(&blocks_u8(s, 1), s, 1);
    let blocks_u16 = |s| owned_u16(&blocks_u8(s, 1), s, 1);
    bench_sizes(c, "canny_u8_gray", blocks, canny(1.0));
    bench_sizes(c, "canny_u8_rgb", blocks_rgb, canny(1.0));
    bench_sizes(c, "canny_u16_gray", blocks_u16, canny(257.0));
    bench_sizes(c, "canny_f32_gray", blocks_f32, canny(1.0));
    // A histogram per channel, then each element through its channel's CDF.
    let equalize = || {
        ViewDto::Image(ImageOp {
            kind: ImageOpKind::HistogramEqualize,
        })
    };
    bench_sizes(c, "equalize_u8_gray", gray, |b| {
        exec(b, |e| e.apply_op(equalize()))
    });
    bench_sizes(c, "equalize_u8_rgb", rgb, |b| {
        exec(b, |e| e.apply_op(equalize()))
    });
    // A crop: rows read where they lie, at the view's own stride.
    bench_sizes(c, "equalize_u8_rgb_cropped", rgb, |b| {
        let s = b.shape()[0];
        exec(b, |e| {
            e.crop(vec![1, 1, 0], vec![s - 1, s - 1, 3])
                .apply_op(equalize())
        })
    });
    let rotate = |angle: f32, interpolation| {
        move |b| {
            exec(b, |e| {
                e.apply_op(ViewDto::Compute(ComputeOp::Rotate {
                    angle,
                    expand: false,
                    interpolation,
                    border_value: 0.0,
                }))
            })
        }
    };
    let rgba = |s| owned_u8(&image_u8(s, 4), s, 4);
    let bilinear = InterpolationType::Bilinear;
    bench_sizes(c, "rotate_30_bilinear_u8_rgb", rgb, rotate(30.0, bilinear));
    bench_sizes(
        c,
        "rotate_30_bilinear_u8_gray",
        gray,
        rotate(30.0, bilinear),
    );
    bench_sizes(
        c,
        "rotate_30_bilinear_u8_rgba",
        rgba,
        rotate(30.0, bilinear),
    );
    bench_sizes(
        c,
        "rotate_30_bilinear_f32_rgb",
        rgb_f32,
        rotate(30.0, bilinear),
    );
    bench_sizes(
        c,
        "rotate_30_nearest_u8_rgb",
        rgb,
        rotate(30.0, InterpolationType::Nearest),
    );
    bench_sizes(c, "rotate_0_u8_rgb", rgb, rotate(0.0, bilinear));

    // convolve2d accumulates in f32 for these inputs. An f32 input is read at
    // the view's own strides: rows in place where they are packed (crop,
    // vertical flip), a transpose or horizontal flip a gathered row at a time.
    let convolve = |side: usize| {
        ViewDto::Filter(ConvolveOp {
            kernel: (0..side * side).map(|i| (i % 7) as f64 - 3.0).collect(),
            normalize: false,
            border: BorderMode::Reflect,
        })
    };
    for side in [3, 5, 9] {
        bench_sizes(c, &format!("convolve2d_k{side}_f32_rgb"), rgb_f32, |b| {
            exec(b, |e| e.apply_op(convolve(side)))
        });
    }
    bench_sizes(c, "convolve2d_k3_f32_rgb_crop", rgb_f32, |b| {
        let s = b.shape()[0];
        exec(b, |e| {
            e.crop(vec![8, 8, 0], vec![s - 8, s - 8, 3])
                .apply_op(convolve(3))
        })
    });
    bench_sizes(c, "convolve2d_k3_f32_rgb_flip_v", rgb_f32, |b| {
        exec(b, |e| e.flip(vec![0]).apply_op(convolve(3)))
    });
    bench_sizes(c, "convolve2d_k3_f32_rgb_flip_h", rgb_f32, |b| {
        exec(b, |e| e.flip(vec![1]).apply_op(convolve(3)))
    });
    bench_sizes(c, "convolve2d_k3_f32_rgb_transpose", rgb_f32, |b| {
        exec(b, |e| e.transpose(vec![1, 0, 2]).apply_op(convolve(3)))
    });
    // A u8 input is converted to f32 first, which reads any view once.
    bench_sizes(c, "convolve2d_k3_u8_rgb", rgb, |b| {
        exec(b, |e| e.apply_op(convolve(3)))
    });
    bench_sizes(c, "convolve2d_k5_u8_rgb", rgb, |b| {
        exec(b, |e| e.apply_op(convolve(5)))
    });
    // sobel/laplacian on a grayscale image: one channel, 3x3.
    bench_sizes(c, "convolve2d_k3_u8_gray", gray, |b| {
        exec(b, |e| e.apply_op(convolve(3)))
    });
    bench_sizes(c, "convolve2d_k3_u8_rgb_transpose", rgb, |b| {
        exec(b, |e| e.transpose(vec![1, 0, 2]).apply_op(convolve(3)))
    });
}

/// Time `op` on the operand pair `make` builds, at every size. Binary ops
/// borrow their operands, so one pair serves every iteration.
fn bench_pairs(
    c: &mut Criterion,
    name: &str,
    op: BinaryOp,
    make: impl Fn(usize) -> (ViewBuffer, ViewBuffer),
) {
    let mut group = c.benchmark_group(name);
    for size in SIZES {
        group.bench_with_input(BenchmarkId::from_parameter(size), &size, |b, &size| {
            let (x, y) = make(size);
            b.iter(|| black_box(op.execute(&x, &y)));
        });
    }
    group.finish();
}

fn owned_u16(data: &[u8], size: usize, channels: usize) -> ViewBuffer {
    let v: Vec<u16> = data.iter().map(|&x| u16::from(x) * 257).collect();
    ViewBuffer::from_vec_with_shape(v, vec![size, size, channels])
}

/// Binary ops (`zip_with`): two operands of one dtype and shape are zipped
/// slice against slice or row against row; otherwise each is read a block
/// at a time, a packed run at once. A transpose or horizontal flip is
/// packed first.
fn binary_kernels(c: &mut Criterion) {
    let rgb = |s| owned_u8(&image_u8(s, 3), s, 3);
    let rgb_u16 = |s| owned_u16(&image_u8(s, 3), s, 3);
    let rgb_f32 = |s| owned_f32(&image_u8(s, 3), s, 3);
    let add = BinaryOp::Add;
    let blend = BinaryOp::Blend;

    bench_pairs(c, "add_u8_rgb", add, |s| (rgb(s), rgb(s)));
    bench_pairs(c, "add_u8_rgb_crop", add, |s| {
        let big = rgb(s + 16);
        let crop = big.slice(&[8, 8, 0], &[s + 8, s + 8, 3]);
        (crop.clone(), crop)
    });
    bench_pairs(c, "add_u8_u16_rgb", add, |s| (rgb(s), rgb_u16(s)));
    bench_pairs(c, "add_u8_flip_v_u16_rgb", add, |s| {
        (rgb(s).flip(&[0]), rgb_u16(s))
    });
    bench_pairs(c, "add_u8_transpose_u16_rgb", add, |s| {
        (rgb(s).permute(&[1, 0, 2]), rgb_u16(s))
    });
    // Broadcasts: a [h, w, 1] mask reads one element per run, a [3] channel
    // vector and a [h, 1, 3] column one pixel per run.
    bench_pairs(c, "blend_f32_rgb_mask", blend, |s| {
        (rgb_f32(s), owned_f32(&image_u8(s, 1), s, 1))
    });
    bench_pairs(c, "blend_f32_rgb_mask_crop", blend, |s| {
        let image = rgb_f32(s + 16).slice(&[8, 8, 0], &[s + 8, s + 8, 3]);
        let mask = owned_f32(&image_u8(s + 16, 1), s + 16, 1);
        (image, mask.slice(&[8, 8, 0], &[s + 8, s + 8, 1]))
    });
    bench_pairs(c, "blend_f32_rgb_channels", blend, |s| {
        let channels = ViewBuffer::from_vec_with_shape(vec![0.2f32, 0.5, 0.9], vec![3]);
        (rgb_f32(s), channels)
    });
    bench_pairs(c, "blend_f32_rgb_column", blend, |s| {
        let column = rgb_f32(s).slice(&[0, 0, 0], &[s, 1, 3]).to_contiguous();
        (rgb_f32(s), column)
    });
    // Contiguous operands of rank 1 and 4: read in place, never packed.
    bench_pairs(c, "add_u8_rank1", add, |s| {
        let v = ViewBuffer::from_vec(image_u8(s, 3));
        (v.clone(), v)
    });
    bench_pairs(c, "add_f32_rank4", add, |s| {
        // Four [s/2, s/2, 3] images: as many elements as one [s, s, 3].
        let h = s / 2;
        let image: Vec<f32> = image_u8(h, 3).iter().map(|&v| f32::from(v)).collect();
        let batch = ViewBuffer::from_vec_with_shape(image.repeat(4), vec![4, h, h, 3]);
        (batch.clone(), batch)
    });
    // A tall, narrow view: a block spans many short rows.
    let mut group = c.benchmark_group("add_u8_flip_v_u16_tall");
    group.bench_function("65536x4", |b| {
        let data = image_u8(512, 3);
        let x = ViewBuffer::from_vec_with_shape(data.clone(), vec![65536, 4, 3]).flip(&[0]);
        let y = ViewBuffer::from_vec_with_shape(
            data.iter().map(|&v| u16::from(v) * 257).collect::<Vec<_>>(),
            vec![65536, 4, 3],
        );
        b.iter(|| black_box(add.execute(&x, &y)));
    });
    group.finish();
}

/// `encode_jpeg_*` is `kernels::jpeg_encode`; `image_jpeg_*` is the encoder of
/// the `image` crate, whose bytes it writes and which it replaced.
fn codec_kernels(c: &mut Criterion) {
    fn image_jpeg(buf: &ViewBuffer) -> Vec<u8> {
        let (h, w) = (buf.shape()[0] as u32, buf.shape()[1] as u32);
        let color = match buf.shape()[2] {
            1 => image::ExtendedColorType::L8,
            _ => image::ExtendedColorType::Rgb8,
        };
        let mut bytes = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 90)
            .encode(buf.as_slice::<u8>(), w, h, color)
            .unwrap();
        bytes
    }
    type Encode = fn(&ViewBuffer) -> Vec<u8>;
    let jpeg: Encode = |b| ImageAdapter::encode_jpeg(b, 90, ChromaResolution::Full).unwrap();
    let half: Encode = |b| ImageAdapter::encode_jpeg(b, 90, ChromaResolution::Half).unwrap();
    let png: Encode = |b| ImageAdapter::encode(b, image::ImageFormat::Png).unwrap();
    for (name, channels, encode) in [
        ("encode_jpeg_q90_rgb", 3, jpeg),
        ("image_jpeg_q90_rgb", 3, image_jpeg),
        ("encode_jpeg_q90_rgb_half_chroma", 3, half),
        ("encode_jpeg_q90_gray", 1, jpeg),
        ("image_jpeg_q90_gray", 1, image_jpeg),
        ("encode_png_rgb", 3, png),
    ] {
        let mut group = c.benchmark_group(name);
        for size in SIZES {
            let buf = owned_u8(&image_u8(size, channels), size, channels);
            group.bench_with_input(BenchmarkId::from_parameter(size), &buf, |b, buf| {
                b.iter(|| black_box(encode(buf)));
            });
        }
        group.finish();
    }
}

/// The half-precision tensor sink's conversion (`sink("tensor", dtype="f16")`).
/// `f16_per_element_*` is the plugin's former row conversion, verbatim (cast
/// to f32, pack, then `f16::from_f32` and a 2-byte `extend_from_slice` per
/// element); `f16_bits_*` is `ViewBuffer::to_f16_bits`, which replaced it.
fn sink_kernels(c: &mut Criterion) {
    fn per_element(buffer: ViewBuffer) -> Vec<u8> {
        let f32_buf = buffer.cast(DType::F32).to_contiguous();
        let f32_slice = f32_buf.as_slice::<f32>();
        let mut bytes: Vec<u8> = Vec::with_capacity(f32_slice.len() * 2);
        for &v in f32_slice {
            bytes.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
        }
        bytes
    }
    let rgb = |s| owned_u8(&image_u8(s, 3), s, 3);
    let rgb_f32 = |s| owned_f32(&image_u8(s, 3), s, 3);
    for (name, make) in [
        ("f32", &rgb_f32 as &dyn Fn(usize) -> ViewBuffer),
        ("u8", &rgb),
    ] {
        bench_sizes(c, &format!("f16_per_element_{name}"), make, |b| {
            ViewBuffer::from_vec(per_element(b))
        });
        bench_sizes(c, &format!("f16_bits_{name}"), make, |b| b.to_f16_bits());
    }
    bench_sizes(c, "f16_per_element_f32_transposed", rgb_f32, |b| {
        ViewBuffer::from_vec(per_element(b.permute(&[1, 0, 2])))
    });
    bench_sizes(c, "f16_bits_f32_transposed", rgb_f32, |b| {
        b.permute(&[1, 0, 2]).to_f16_bits()
    });
}

/// A 256-bin histogram of a gray image: over a given range, over the one it
/// detects, and each pixel's bin.
fn histogram_kernels(c: &mut Criterion) {
    type Make = fn(usize) -> ViewBuffer;
    let images: [(&str, Make); 3] = [
        ("u8", |s| owned_u8(&image_u8(s, 1), s, 1)),
        ("u16", |s| {
            owned_u8(&image_u8(s, 1), s, 1).cast_to(DType::U16)
        }),
        ("f32", |s| owned_f32(&image_u8(s, 1), s, 1)),
    ];
    let ranged = HistogramOp::new(256).with_range(0.0, 256.0);
    let ops = [
        ("counts", ranged.clone()),
        ("detected_range", HistogramOp::new(256)),
        ("quantized", ranged.with_output(HistogramOutput::Quantized)),
    ];
    for (dtype, make) in images {
        for (name, op) in &ops {
            bench_sizes(c, &format!("histogram_{name}_{dtype}"), make, |b| {
                op.execute(&b).unwrap()
            });
        }
    }
}

/// Statistics of an RGB image, whole and per axis (0 down each column, 2
/// over each pixel's channels), and the normalization that reads two of its
/// percentiles.
fn statistic_kernels(c: &mut Criterion) {
    let rgb = |s| owned_u8(&image_u8(s, 3), s, 3);
    let rgb_f32 = |s| owned_f32(&image_u8(s, 3), s, 3);
    let rgb_u16 = |s| owned_u16(&image_u8(s, 3), s, 3);
    let inputs = [
        ("u8", &rgb as &dyn Fn(usize) -> ViewBuffer),
        ("u16", &rgb_u16),
        ("f32", &rgb_f32),
    ];
    let reduce = |name: &str, axis| ReductionOp::By {
        reduction: Reduction::parse(name).unwrap(),
        axis,
    };
    for (dtype, make) in inputs {
        for name in ["mean", "std", "median"] {
            let op = reduce(name, None);
            bench_sizes(c, &format!("reduce_{name}_{dtype}"), make, |b| {
                op.execute(&b)
            });
        }
        for (name, axis) in [("mean", 0), ("mean", 2), ("std", 2), ("max", 0)] {
            let op = reduce(name, Some(axis));
            bench_sizes(c, &format!("reduce_{name}_{dtype}_axis{axis}"), make, |b| {
                op.execute(&b)
            });
        }
        for axis in [0, 2] {
            bench_sizes(c, &format!("argmax_{dtype}_axis{axis}"), make, |b| {
                ReductionOp::ArgMax { axis }.execute(&b)
            });
        }
        bench_sizes(c, &format!("normalize_percentile_{dtype}"), make, |b| {
            exec(b, |e| {
                e.apply_op(ViewDto::Compute(ComputeOp::NormalizePercentile {
                    low: Percent::new(1.0).unwrap(),
                    high: Percent::new(99.0).unwrap(),
                    out_dtype: None,
                }))
            })
        });
    }
}

fn config() -> Criterion {
    Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(2))
}

criterion_group! {
    name = benches;
    config = config();
    targets = color_kernels, color_convert_kernels, value_kernels, layout_kernels, pad_kernels, spatial_kernels, binary_kernels, codec_kernels, sink_kernels, statistic_kernels, histogram_kernels
}
criterion_main!(benches);
