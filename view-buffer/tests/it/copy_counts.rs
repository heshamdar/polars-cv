//! Copies of a buffer's elements, counted.
//!
//! Image encoding reads the buffer's pixels in place, and appending a buffer
//! to a flat values vector copies each element once.
//!
//! A copy of the pixels is one allocation the size of the image, so the
//! number of image-sized allocations made while encoding a flat (highly
//! compressible) image is the observable. A codec may need one of its own:
//! PNG stores 16-bit samples big-endian, so its encoder byte-swaps them into
//! a new buffer. Anything beyond the codec's own is a copy of ours. Tracked
//! per thread, so tests running concurrently in this binary do not see each
//! other's allocations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use view_buffer::interop::image::ImageAdapter;
use view_buffer::{ChromaResolution, ViewBuffer};

struct Tracking;

thread_local! {
    /// Allocations of at least this many bytes are counted; 0 is off.
    static THRESHOLD: Cell<usize> = const { Cell::new(0) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
    /// Those of them that are zeros of the system.
    static ZEROED: Cell<usize> = const { Cell::new(0) };
    /// Allocations of at least this many bytes are refused.
    static REFUSED: Cell<usize> = const { Cell::new(usize::MAX) };
}

/// Counts an allocation if it is large enough, and says so.
fn note(size: usize) -> bool {
    // `try_with`: the allocator also runs during thread teardown.
    let is_large = THRESHOLD.try_with(|t| t.get() != 0 && size >= t.get());
    let is_large = is_large.unwrap_or(false);
    if is_large {
        let _ = COUNT.try_with(|c| c.set(c.get() + 1));
    }
    is_large
}

fn is_refused(size: usize) -> bool {
    REFUSED.try_with(|most| size >= most.get()).unwrap_or(false)
}

// SAFETY: every method counts, then forwards its arguments unchanged to
// `System`, so the caller's `GlobalAlloc` obligations pass straight through; or
// says that there is no memory, which it may at any time.
unsafe impl GlobalAlloc for Tracking {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        if is_refused(layout.size()) {
            return std::ptr::null_mut();
        }
        // SAFETY: the caller upholds `GlobalAlloc`'s contract for these arguments.
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if note(layout.size()) {
            let _ = ZEROED.try_with(|c| c.set(c.get() + 1));
        }
        if is_refused(layout.size()) {
            return std::ptr::null_mut();
        }
        // SAFETY: the caller upholds `GlobalAlloc`'s contract for these arguments.
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note(new_size);
        if is_refused(new_size) {
            return std::ptr::null_mut();
        }
        // SAFETY: the caller upholds `GlobalAlloc`'s contract for these arguments.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller upholds `GlobalAlloc`'s contract for these arguments.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Tracking = Tracking;

/// How many allocations of at least `threshold` bytes `f` makes on this
/// thread.
fn large_allocations<R>(threshold: usize, f: impl FnOnce() -> R) -> (R, usize) {
    COUNT.with(|c| c.set(0));
    THRESHOLD.with(|t| t.set(threshold));
    let out = f();
    THRESHOLD.with(|t| t.set(0));
    (out, COUNT.with(Cell::get))
}

const H: usize = 512;
const W: usize = 512;

fn flat_u8(channels: usize) -> ViewBuffer {
    ViewBuffer::from_vec(vec![7u8; H * W * channels]).reshape(vec![H, W, channels])
}

fn flat_u16(channels: usize) -> ViewBuffer {
    ViewBuffer::from_vec(vec![7u16; H * W * channels]).reshape(vec![H, W, channels])
}

/// Encoding `buf` makes no image-sized allocation beyond the `codec_own`
/// the codec itself needs.
fn assert_no_pixel_copy(
    label: &str,
    buf: &ViewBuffer,
    codec_own: usize,
    encode: impl FnOnce(&ViewBuffer) -> Vec<u8>,
) {
    let image_bytes = buf.shape().iter().product::<usize>() * buf.dtype().size_of();
    let (encoded, count) = large_allocations(image_bytes, || encode(buf));
    assert!(!encoded.is_empty(), "{label}: nothing encoded");
    assert!(
        count <= codec_own,
        "{label}: {count} image-sized allocations while encoding, the codec needs \
         {codec_own} — the pixels were copied"
    );
}

#[test]
fn png_encodes_every_native_layout_in_place() {
    for c in 1..=4 {
        assert_no_pixel_copy(&format!("png u8 x{c}"), &flat_u8(c), 0, |b| {
            ImageAdapter::encode(b, image::ImageFormat::Png).unwrap()
        });
        // The big-endian swap.
        assert_no_pixel_copy(&format!("png u16 x{c}"), &flat_u16(c), 1, |b| {
            ImageAdapter::encode(b, image::ImageFormat::Png).unwrap()
        });
    }
}

/// With or without alpha, and from a view with packed rows.
#[test]
fn jpeg_encodes_every_layout_with_packed_rows_in_place() {
    for c in 1..=4 {
        let image = flat_u8(c);
        let crop = image.slice(&[1, 1, 0], &[H - 1, W - 1, c]);
        let flipped = image.flip(&[0]);
        for (layout, buf) in [("whole", image), ("crop", crop), ("flip_v", flipped)] {
            assert_no_pixel_copy(&format!("jpeg u8 x{c} {layout}"), &buf, 0, |b| {
                ImageAdapter::encode_jpeg(b, 90, ChromaResolution::Full).unwrap()
            });
        }
    }
}

#[test]
fn a_rank_2_buffer_encodes_in_place() {
    let buf = ViewBuffer::from_vec(vec![7u8; H * W]).reshape(vec![H, W]);
    assert_no_pixel_copy("png u8 [H, W]", &buf, 0, |b| {
        ImageAdapter::encode(b, image::ImageFormat::Png).unwrap()
    });
}

/// JPEG has no alpha: a `GrayA`/`RGBA` buffer encodes without it.
#[test]
fn jpeg_with_alpha_encodes_without_it() {
    for (c, decoded_channels) in [(2usize, 1u8), (4, 3)] {
        let bytes = ImageAdapter::encode_jpeg(&flat_u8(c), 90, ChromaResolution::Full).unwrap();
        let decoded = image::load_from_memory(&bytes).unwrap();
        assert_eq!(decoded.color().channel_count(), decoded_channels, "x{c}");
        assert_eq!((decoded.width(), decoded.height()), (W as u32, H as u32));
    }
}

/// Every layout a view can have: contiguous, permuted, flipped (negative
/// strides) and a sliced window with an offset.
fn layouts() -> Vec<(&'static str, ViewBuffer)> {
    let base =
        ViewBuffer::from_vec((0..(6 * 5 * 3) as u16).collect::<Vec<_>>()).reshape(vec![6, 5, 3]);
    vec![
        ("contiguous", base.clone()),
        ("permuted", base.permute(&[1, 0, 2])),
        ("inner permuted", base.permute(&[2, 1, 0])),
        ("flipped", base.flip(&[0, 1])),
        ("sliced", base.slice(&[1, 1, 0], &[5, 4, 2])),
    ]
}

#[test]
fn append_to_appends_the_row_major_elements() {
    for (label, buf) in layouts() {
        let mut out: Vec<u16> = vec![9, 9];
        buf.append_to(&mut out);
        let expected = buf.to_contiguous();
        assert_eq!(&out[..2], &[9, 9], "{label}: existing elements kept");
        assert_eq!(&out[2..], expected.as_slice::<u16>(), "{label}");
    }
}

#[test]
fn append_to_copies_each_element_once() {
    for (label, buf) in layouts() {
        let n = buf.shape().iter().product::<usize>();
        let mut out: Vec<u16> = Vec::with_capacity(n);
        // Anything the size of the view is an intermediate copy: the
        // destination is already reserved.
        let ((), count) = large_allocations(n * 2, || buf.append_to(&mut out));
        assert_eq!(count, 0, "{label}: an intermediate copy");
        assert_eq!(out.len(), n, "{label}");
    }
}

#[test]
#[should_panic(expected = "dtype")]
fn append_to_refuses_another_element_type() {
    let buf = ViewBuffer::from_vec(vec![1u8, 2, 3]);
    buf.append_to(&mut Vec::<u16>::new());
}

// --- Header reads: a size a file claims is not one it has ---

/// A WebP chunk claims up to 4 GiB. Room for that was made before the chunk
/// was read, which ends the process where there is none.
#[test]
fn a_tag_read_makes_room_for_what_the_file_holds() {
    use image::ImageEncoder;
    let mut file = Vec::new();
    let mut encoder = image::codecs::webp::WebPEncoder::new_lossless(&mut file);
    encoder.set_exif_metadata(vec![0; 26]).unwrap();
    encoder
        .write_image(&[7; 2 * 2 * 3], 2, 2, image::ExtendedColorType::Rgb8)
        .unwrap();
    let size = file.windows(4).position(|name| name == b"EXIF").unwrap() + 4;
    file[size..size + 4].copy_from_slice(&(u32::MAX - 1).to_le_bytes());
    let (tag, count) = large_allocations(1 << 16, || ImageAdapter::orientation(&file));
    assert_eq!((tag, count), (None, 0));
    assert_eq!(ImageAdapter::decode(&file).unwrap().shape(), [2, 2, 3]);
}

// --- Element-wise ops: which allocations a solely owned buffer pays ---

use std::sync::Arc;
use view_buffer::execution::ExecutionPlan;
use view_buffer::ops::scalar::{FusedKernel, ScalarOp};
use view_buffer::{DType, FilterType, NormalizeMethod, ViewExpr};

/// Run `build` on `buf` the way the plugin's executor does: plan from a
/// clone, drop the plan's copy, and execute with the source moved in, so the
/// buffer reaches the op as its sole owner.
fn run_owned(buf: ViewBuffer, build: impl Fn(&Arc<ViewExpr>) -> Arc<ViewExpr>) -> ViewBuffer {
    let steps = build(&ViewExpr::new_source(buf.clone())).plan().steps;
    ExecutionPlan { source: buf, steps }.execute()
}

/// A patterned `[H, W, c]` u8 image (not flat, so a wrong in-place result
/// would show in the values).
fn pattern_u8(channels: usize) -> ViewBuffer {
    let data: Vec<u8> = (0..H * W * channels)
        .map(|i| (i * 31 % 251) as u8)
        .collect();
    ViewBuffer::from_vec(data).reshape(vec![H, W, channels])
}

/// How many allocations the size of `buf`'s u8 pixels running `build` on a
/// solely owned `buf` makes, with the result.
fn owned_u8_allocations(
    buf: ViewBuffer,
    build: impl Fn(&Arc<ViewExpr>) -> Arc<ViewExpr>,
) -> (ViewBuffer, usize) {
    let image_bytes = buf.shape().iter().product::<usize>();
    large_allocations(image_bytes, || run_owned(buf, build))
}

#[test]
fn a_solely_owned_u8_invert_writes_in_place() {
    let (out, count) = owned_u8_allocations(pattern_u8(3), |e| e.invert());
    assert_eq!(out.dtype(), DType::U8);
    assert_eq!(out.as_slice::<u8>()[..4], [255, 224, 193, 162]);
    assert_eq!(count, 0, "invert allocated a buffer only it reads");
}

#[test]
fn a_shared_u8_invert_allocates_its_output_once() {
    let buf = pattern_u8(3);
    let keep = buf.clone();
    let image_bytes = buf.shape().iter().product::<usize>();
    let (out, count) = large_allocations(image_bytes, || run_owned(buf, |e| e.invert()));
    assert_eq!(count, 1, "a shared input must be copied once, not written");
    assert_eq!(
        keep.as_slice::<u8>()[..2],
        [0, 31],
        "the shared input was written"
    );
    assert_eq!(out.as_slice::<u8>()[..2], [255, 224]);
}

#[test]
fn a_solely_owned_u8_to_u8_fused_chain_writes_in_place() {
    let mut kernel = FusedKernel::new();
    kernel.push(ScalarOp::Mul(1.2));
    kernel.push(ScalarOp::Add(-10.0));
    kernel.push(ScalarOp::Clamp(0.0, 255.0));
    kernel.out_dtype = DType::U8;
    let (out, count) = owned_u8_allocations(pattern_u8(3), |e| e.fused(kernel.clone()));
    assert_eq!(out.dtype(), DType::U8);
    // 31 * 1.2 - 10 = 27.2 -> 27; 62 * 1.2 - 10 = 64.4 -> 64.
    assert_eq!(out.as_slice::<u8>()[..3], [0, 27, 64]);
    assert_eq!(
        count, 0,
        "a u8 -> u8 chain allocated a buffer only it reads"
    );
}

#[test]
fn a_solely_owned_u8_threshold_writes_in_place() {
    let (out, count) = owned_u8_allocations(pattern_u8(1), |e| e.threshold(100.0));
    assert_eq!(out.as_slice::<u8>()[..5], [0, 0, 0, 0, 255]);
    assert_eq!(count, 0, "threshold allocated a buffer only it reads");
}

/// u8 -> f32 needs exactly one new buffer: the f32 output. The old path
/// cast to f32 first and then mapped into a second f32 buffer.
#[test]
fn a_u8_preset_normalize_allocates_only_its_f32_output() {
    let (mean, std) = (vec![123.7, 116.3, 103.5], vec![58.4, 57.1, 57.4]);
    let (out, count) = owned_u8_allocations(pattern_u8(3), |e| {
        e.normalize_preset(mean.clone(), std.clone(), DType::F32)
    });
    assert_eq!(out.dtype(), DType::F32);
    assert_eq!(out.as_slice::<f32>()[0], (0.0 - 123.7f32) / 58.4);
    assert_eq!(
        count, 1,
        "{count} image-sized allocations, the f32 output is the only one needed"
    );
}

/// Unchanged behaviour, pinned beside the new cases: an f32 scale on a
/// solely owned buffer writes in place.
#[test]
fn a_solely_owned_f32_scale_writes_in_place() {
    let data: Vec<f32> = (0..H * W).map(|i| i as f32).collect();
    let buf = ViewBuffer::from_vec(data).reshape(vec![H, W]);
    let (out, count) = large_allocations(H * W * 4, || run_owned(buf, |e| e.scale(2.0)));
    assert_eq!(out.as_slice::<f32>()[..3], [0.0, 2.0, 4.0]);
    assert_eq!(count, 0);
}

/// Resize reads a crop or a vertical flip where it lies: the output is the
/// only buffer the size of the view's pixels. Packing the view first, as
/// resize once did, is a second one. The output is made larger than the view
/// so it is counted; fast_image_resize's own scratch is warmed up first (it
/// keeps it per thread, across calls).
#[test]
fn resizing_a_view_with_packed_rows_allocates_only_its_output() {
    let views = [
        ("crop", pattern_u8(3).slice(&[64, 32, 0], &[448, 416, 3])),
        (
            "flip_v",
            pattern_u8(3).slice(&[0, 0, 0], &[384, 384, 3]).flip(&[0]),
        ),
    ];
    // Nearest is the engine's own gather (`kernels::resample::nearest`),
    // the others fir's: both read the view where it lies.
    for filter in [FilterType::Triangle, FilterType::Nearest] {
        for (label, view) in views.clone() {
            let (h, w) = (view.shape()[0] as u32 + 16, view.shape()[1] as u32 + 16);
            run_owned(view.clone(), |e| e.resize(w, h, filter));
            let view_bytes = view.shape().iter().product::<usize>();
            let (out, count) =
                large_allocations(view_bytes, || run_owned(view, |e| e.resize(w, h, filter)));
            assert_eq!(
                out.shape(),
                [h as usize, w as usize, 3],
                "{label} {filter:?}"
            );
            assert_eq!(
                count, 1,
                "{label} {filter:?}: {count} view-sized allocations, the output is the only one needed"
            );
        }
    }
}

/// Grayscale reads a crop or a vertical flip where it lies: the output is the
/// only allocation the size of the gray image. A planned pack of the view in
/// front of it is a second one, three times the size.
#[test]
fn grayscale_of_a_view_with_packed_rows_allocates_only_its_output() {
    let views = [
        ("crop", pattern_u8(3).slice(&[64, 32, 0], &[448, 416, 3])),
        ("flip_v", pattern_u8(3).flip(&[0])),
    ];
    for (label, view) in views {
        let (h, w) = (view.shape()[0], view.shape()[1]);
        let (out, count) = large_allocations(h * w, || run_owned(view, |e| e.grayscale()));
        assert_eq!(out.shape(), [h, w, 1], "{label}");
        assert_eq!(
            count, 1,
            "{label}: {count} gray-image-sized allocations, the output is the only one needed"
        );
    }
}

/// Views of a patterned image that no kernel can read as packed rows or as
/// one slice: a horizontal flip, a transpose, and a crop (packed rows, but
/// not one run).
fn views_u8(channels: usize) -> Vec<(&'static str, ViewBuffer)> {
    vec![
        ("flip_h", pattern_u8(channels).flip(&[1])),
        ("transpose", pattern_u8(channels).permute(&[1, 0, 2])),
        (
            "crop",
            pattern_u8(channels).slice(&[64, 32, 0], &[448, 416, channels]),
        ),
    ]
}

/// Allocations at least the size of `view`'s u8 elements running `build` on
/// it, with the result.
fn view_allocations(
    view: ViewBuffer,
    build: impl Fn(&Arc<ViewExpr>) -> Arc<ViewExpr>,
) -> (ViewBuffer, usize) {
    let view_bytes = view.shape().iter().product::<usize>();
    large_allocations(view_bytes, || run_owned(view, build))
}

/// A per-value op reads a view where it lies, whatever strategy runs it (an
/// integer map, a table, blocks of f32 passes, a statistic first): its output
/// is the only allocation the size of the view. Packing the view first, in
/// the planner (`RequiresContiguous`) or the kernel, is a second.
#[test]
fn per_value_ops_on_a_view_allocate_only_their_output() {
    let (mean, std) = (vec![123.7, 116.3, 103.5], vec![58.4, 57.1, 57.4]);
    let mut chain = FusedKernel::new();
    chain.push(ScalarOp::Mul(1.2));
    chain.push(ScalarOp::Add(-10.0));
    chain.push(ScalarOp::Clamp(0.0, 255.0));
    chain.out_dtype = DType::U8;
    type Build = Box<dyn Fn(&Arc<ViewExpr>) -> Arc<ViewExpr>>;
    let ops: Vec<(&str, Build)> = vec![
        ("invert", Box::new(|e| e.invert())),
        ("adjust_gamma", Box::new(|e| e.adjust_gamma(0.7))),
        ("fused u8 chain", Box::new(move |e| e.fused(chain.clone()))),
        ("scale", Box::new(|e| e.scale(0.5))),
        (
            "preset normalize",
            Box::new(move |e| e.normalize_preset(mean.clone(), std.clone(), DType::F32)),
        ),
        (
            "z-score normalize",
            Box::new(|e| e.normalize(NormalizeMethod::ZScore, DType::F32)),
        ),
        (
            "min-max normalize",
            Box::new(|e| e.normalize(NormalizeMethod::MinMax, DType::U8)),
        ),
        ("adjust_contrast", Box::new(|e| e.adjust_contrast(1.4))),
        ("cast", Box::new(|e| e.cast(DType::U16))),
    ];
    for (op, build) in &ops {
        for (layout, view) in views_u8(3) {
            let (h, w) = (view.shape()[0], view.shape()[1]);
            let (out, count) = view_allocations(view, build);
            assert_eq!(out.shape(), [h, w, 3], "{op} of {layout}");
            assert_eq!(
                count, 1,
                "{op} of {layout}: {count} view-sized allocations, the output is the only one needed"
            );
        }
    }
}

/// Threshold reads any view where it lies: its u8 output is the only
/// allocation the size of the view.
#[test]
fn threshold_of_any_view_allocates_only_its_output() {
    for (layout, view) in views_u8(1) {
        let (out, count) = view_allocations(view, |e| e.threshold(100.0));
        assert_eq!(out.dtype(), DType::U8, "{layout}");
        assert_eq!(count, 1, "{layout}: {count} view-sized allocations");
    }
}

/// Grayscale reads any view where it lies, not only one with packed rows:
/// the gray output is the only allocation the size of the gray image. A
/// horizontal flip or a transpose was packed first (three times the size).
#[test]
fn grayscale_of_any_view_allocates_only_its_output() {
    for channels in [3, 4] {
        for (layout, view) in views_u8(channels) {
            let (h, w) = (view.shape()[0], view.shape()[1]);
            let (out, count) = large_allocations(h * w, || run_owned(view, |e| e.grayscale()));
            assert_eq!(out.shape(), [h, w, 1], "{channels} channels, {layout}");
            assert_eq!(
                count, 1,
                "{channels} channels, {layout}: {count} gray-image-sized allocations"
            );
        }
    }
    // Any dtype: the typed kernel packed every input that was not contiguous.
    let data: Vec<u16> = (0..H * W * 3).map(|i| (i * 31 % 65521) as u16).collect();
    let view = ViewBuffer::from_vec(data).reshape(vec![H, W, 3]).flip(&[1]);
    let (out, count) = large_allocations(H * W * 2, || run_owned(view, |e| e.grayscale()));
    assert_eq!(out.dtype(), DType::U16);
    assert_eq!(count, 1, "u16 flip_h: {count} gray-image-sized allocations");
}

// --- Layout bookkeeping: what a row pays before any pixel moves ---

/// Cloning a buffer and asking its layout questions allocates nothing, at
/// any rank an image or a batch of images has. They run several times per
/// row, so on small rows a heap copy of the shape and strides per call was
/// most of the executor's per-row cost (performance plan, phase 5).
#[test]
fn layout_bookkeeping_allocates_nothing() {
    let buffers = [
        ("rank 1", ViewBuffer::from_vec(vec![1u8; 64])),
        (
            "rank 2",
            ViewBuffer::from_vec(vec![1u8; 64]).reshape(vec![8, 8]),
        ),
        (
            "rank 3",
            ViewBuffer::from_vec(vec![1u8; 192]).reshape(vec![8, 8, 3]),
        ),
        (
            "rank 4",
            ViewBuffer::from_vec(vec![1u8; 384]).reshape(vec![2, 8, 8, 3]),
        ),
    ];
    for (label, buf) in buffers {
        let ((), count) = large_allocations(1, || {
            let copy = buf.clone();
            assert!(copy.layout_facts().is_contiguous());
            let _ = copy.layout_facts().is_dense_rows();
            let packed = copy.to_contiguous();
            assert_eq!(packed.as_slice::<u8>().len(), buf.as_slice::<u8>().len());
            let _ = copy.flip(&[0]);
            let _ = copy.strides_bytes();
        });
        assert_eq!(count, 0, "{label}: {count} allocations");
    }
}

// --- Handing a buffer to Polars: a copy, when one is made, is made once ---

/// Every storage a view can sit on when it reaches the numpy sink: the
/// engine's own allocation (solely owned, and shared with another holder)
/// and a Polars buffer it was read from in place.
#[cfg(feature = "polars_interop")]
fn handed_over_views() -> Vec<(String, ViewBuffer, Option<ViewBuffer>)> {
    let polars_backed = || {
        let bytes = pattern_u8(3).to_contiguous().as_slice::<u8>().to_vec();
        ViewBuffer::from_polars_buffer(
            polars_buffer::Buffer::from(bytes),
            0,
            vec![H, W, 3],
            DType::U8,
        )
    };
    let mut out = Vec::new();
    for (layout, view) in views_u8(3) {
        out.push((format!("owned {layout}"), view, None));
    }
    for (layout, view) in views_u8(3) {
        let holder = view.clone();
        out.push((format!("shared {layout}"), view, Some(holder)));
    }
    let base = polars_backed();
    out.push(("polars flip_h".into(), base.flip(&[1]), None));
    out.push(("polars transpose".into(), base.permute(&[1, 0, 2]), None));
    out.push((
        "polars crop".into(),
        base.slice(&[64, 32, 0], &[448, 416, 3]),
        None,
    ));
    out
}

/// Materializing a view for Polars packs its elements once, straight into
/// the buffer Polars receives. Packing into an intermediate and copying that
/// is a second view-sized allocation.
#[cfg(feature = "polars_interop")]
#[test]
fn materializing_a_strided_handover_copies_once() {
    for (label, view, _holder) in handed_over_views() {
        let expected = view.to_contiguous().as_slice::<u8>().to_vec();
        let view_bytes = expected.len();
        let ((data, shape, strides, offset, _), count) = large_allocations(view_bytes, || {
            view.into_polars_buffer_strided_with_policy(view_buffer::SlicePolicy::AlwaysCopy)
        });
        assert_eq!(
            count, 1,
            "{label}: {count} view-sized allocations, one is the copy"
        );
        assert_eq!(offset, 0, "{label}");
        assert_eq!(strides, vec![(shape[1] * 3) as isize, 3, 1], "{label}");
        assert_eq!(data.as_slice(), &expected[..], "{label}");
    }
}

/// The same for the unstrided handover, which always packs a strided view.
#[cfg(feature = "polars_interop")]
#[test]
fn materializing_an_unstrided_handover_copies_once() {
    for (label, view, _holder) in handed_over_views() {
        let expected = view.to_contiguous().as_slice::<u8>().to_vec();
        let view_bytes = expected.len();
        let ((data, _, _), count) = large_allocations(view_bytes, || {
            view.into_polars_buffer_with_policy(Default::default())
        });
        assert_eq!(
            count, 1,
            "{label}: {count} view-sized allocations, one is the copy"
        );
        assert_eq!(data.as_slice(), &expected[..], "{label}");
    }
}

/// `compact` copies a view that reads only part of its storage, once, and
/// leaves one that is its whole storage (or a packed run of a Polars buffer,
/// which it slices) where it lies.
#[cfg(feature = "polars_interop")]
#[test]
fn compact_copies_only_a_view_that_is_not_its_whole_storage() {
    let polars_rows = {
        let bytes = pattern_u8(3).as_slice::<u8>().to_vec();
        ViewBuffer::from_polars_buffer(
            polars_buffer::Buffer::from(bytes),
            0,
            vec![H, W, 3],
            DType::U8,
        )
        .slice(&[64, 0, 0], &[448, W, 3])
    };
    let cases: Vec<(String, ViewBuffer, usize)> = views_u8(3)
        .into_iter()
        .map(|(layout, view)| (format!("owned {layout}"), view, 1))
        .chain([
            (
                "owned crop of whole rows".into(),
                pattern_u8(3).slice(&[64, 0, 0], &[448, W, 3]),
                1,
            ),
            ("owned whole image".into(), pattern_u8(3), 0),
            ("polars crop of whole rows".into(), polars_rows, 0),
        ])
        .collect();
    for (label, view, copies) in cases {
        let expected = view.to_contiguous().as_slice::<u8>().to_vec();
        let (compact, count) = large_allocations(expected.len(), || view.compact());
        assert_eq!(count, copies, "{label}: view-sized allocations");
        assert_eq!(compact.as_slice::<u8>(), &expected[..], "{label}");
        let (data, _, strides, offset, _) = compact.into_polars_buffer_strided();
        assert_eq!(
            (data.len(), offset),
            (expected.len(), 0),
            "{label}: holds only its elements"
        );
        assert_eq!(strides[2], 1, "{label}");
    }
}

// --- Reading an operand: what a layout costs, at any rank, dtype and size ---

use view_buffer::{apply_mask, BinaryOp};

/// A patterned buffer of `shape` in `dtype`.
fn patterned(shape: &[usize], dtype: DType) -> ViewBuffer {
    let n = shape.iter().product::<usize>();
    let data: Vec<u8> = (0..n).map(|i| (i * 37 % 241) as u8).collect();
    ViewBuffer::from_vec_with_shape(data, shape.to_vec()).cast(dtype)
}

/// The ways an operand of shape `[h, w, tail..]` can arrive, each cut from a
/// larger base: contiguous, a crop and a vertical flip (packed rows), a
/// horizontal flip and a transpose (neither).
fn operand_layouts(
    h: usize,
    w: usize,
    tail: &[usize],
    dtype: DType,
) -> Vec<(&'static str, ViewBuffer)> {
    let shape = |a: usize, b: usize| [&[a, b][..], tail].concat();
    let ends = |a: usize, b: usize| [&[a, b][..], tail].concat();
    let zeros = |a: usize, b: usize| [&[a, b][..], &vec![0; tail.len()]].concat();
    let base = patterned(&shape(h + 8, w + 8), dtype);
    let mut swap: Vec<usize> = (0..2 + tail.len()).collect();
    swap.swap(0, 1);
    let transposed = patterned(&shape(w + 8, h + 8), dtype).permute(&swap);
    vec![
        ("contiguous", patterned(&shape(h, w), dtype)),
        ("crop", base.slice(&zeros(3, 2), &ends(3 + h, 2 + w))),
        (
            "vflip",
            base.flip(&[0]).slice(&zeros(1, 1), &ends(1 + h, 1 + w)),
        ),
        (
            "hflip",
            base.flip(&[1]).slice(&zeros(2, 0), &ends(2 + h, w)),
        ),
        ("transpose", transposed.slice(&zeros(0, 1), &ends(h, 1 + w))),
    ]
}

/// A buffer of every rank 1-5, contiguous, of 4096 elements.
fn contiguous_of_every_rank(dtype: DType) -> Vec<ViewBuffer> {
    [
        &[4096][..],
        &[64, 64],
        &[32, 32, 4],
        &[4, 16, 16, 4],
        &[2, 4, 8, 8, 8],
    ]
    .iter()
    .map(|shape| {
        assert_eq!(shape.iter().product::<usize>(), 4096, "{shape:?}");
        patterned(shape, dtype)
    })
    .collect()
}

/// A contiguous buffer is already every layout a reader asks for, at any
/// rank: asking for it packed, as packed rows or compacted copies nothing.
/// `to_dense_rows` once packed every rank but 2 and 3, contiguous or not.
#[test]
fn a_contiguous_buffer_of_any_rank_is_read_without_a_copy() {
    for dtype in [DType::U8, DType::F32] {
        for buf in contiguous_of_every_rank(dtype) {
            let bytes = 4096 * dtype.size_of();
            let (_, count) = large_allocations(bytes, || {
                (buf.to_contiguous(), buf.to_dense_rows(), buf.compact())
            });
            assert_eq!(count, 0, "{dtype:?} {:?}: {count} copies", buf.shape());
        }
    }
}

/// A binary op on contiguous operands of any rank allocates only its output,
/// whatever their dtypes.
#[test]
fn a_binary_op_on_contiguous_operands_of_any_rank_allocates_only_its_output() {
    for (da, db) in [
        (DType::U8, DType::U8),
        (DType::U8, DType::U16),
        (DType::F32, DType::F64),
    ] {
        for (a, b) in contiguous_of_every_rank(da)
            .iter()
            .zip(contiguous_of_every_rank(db))
        {
            for op in [BinaryOp::Add, BinaryOp::Blend] {
                let (out, count) = large_allocations(4096, || op.execute(a, &b));
                assert_eq!(out.shape(), a.shape());
                assert_eq!(
                    count,
                    1,
                    "{op:?} of {da:?} and {db:?} {:?}: {count} operand-sized allocations, the output is the only one needed",
                    a.shape()
                );
            }
        }
    }
}

/// Every allocation `f` makes, of any size.
fn all_allocations<R>(f: impl FnOnce() -> R) -> usize {
    large_allocations(1, f).1
}

/// The binary op cases at height `h`: every pair of operand layouts, for
/// three dtype pairs (one zipped directly, two converted a block at a time).
fn binary_cases(h: usize) -> Vec<(String, ViewBuffer, ViewBuffer)> {
    let w = 24;
    let mut cases = Vec::new();
    for (da, db) in [
        (DType::U8, DType::U8),
        (DType::U8, DType::U16),
        (DType::F32, DType::F64),
    ] {
        for (la, a) in operand_layouts(h, w, &[3], da) {
            for (lb, b) in operand_layouts(h, w, &[3], db) {
                cases.push((format!("{da:?} {la} with {db:?} {lb}"), a.clone(), b));
            }
        }
    }
    cases
}

/// How many allocations a binary op makes does not depend on the size of its
/// operands, for every layout and dtype pair: a row table or a
/// scratch buffer rebuilt per row or per block grows with the input, and is
/// work no output shows. (Building every row's slice for each block made a
/// tall view 58x slower than packing it.)
#[test]
fn a_binary_ops_allocation_count_does_not_grow_with_its_operands() {
    let (small, tall) = (binary_cases(16), binary_cases(16 * 64));
    for ((label, a, b), (_, ta, tb)) in small.iter().zip(&tall) {
        for op in [BinaryOp::Add, BinaryOp::Blend] {
            let n = all_allocations(|| op.execute(a, b));
            let n_tall = all_allocations(|| op.execute(ta, tb));
            assert_eq!(
                n, n_tall,
                "{op:?} {label}: {n} allocations at height 16, {n_tall} at 1024"
            );
        }
    }
}

/// The masks `apply_mask` can meet at height `h`: `[h, w, 3]` and `[h, w]`,
/// in every layout, over a contiguous u8 image.
fn mask_cases(h: usize) -> Vec<(String, ViewBuffer, ViewBuffer)> {
    let w = 24;
    let image = patterned(&[h, w, 3], DType::U8);
    let mut cases = Vec::new();
    for tail in [&[3][..], &[]] {
        for (lm, m) in operand_layouts(h, w, tail, DType::U8) {
            cases.push((format!("{} mask {lm}", 2 + tail.len()), image.clone(), m));
        }
    }
    cases
}

/// `apply_mask` allocates the same number of times at any size.
#[test]
fn apply_masks_allocation_count_does_not_grow_with_its_operands() {
    let (small, tall) = (mask_cases(16), mask_cases(16 * 64));
    for ((label, a, m), (_, ta, tm)) in small.iter().zip(&tall) {
        for invert in [false, true] {
            let n = all_allocations(|| apply_mask(a, m, invert));
            let n_tall = all_allocations(|| apply_mask(ta, tm, invert));
            assert_eq!(
                n, n_tall,
                "{label}, invert={invert}: {n} allocations at height 16, {n_tall} at 1024"
            );
        }
    }
}

/// A mask with packed rows (a crop, a vertical flip), of either rank, costs
/// `apply_mask` no copy beyond what the same mask contiguous costs.
#[test]
fn apply_mask_reads_a_mask_with_packed_rows_in_place() {
    let (h, w) = (256, 192);
    let image = patterned(&[h, w, 3], DType::U8);
    for tail in [&[3][..], &[]] {
        let mask_bytes = h * w * tail.iter().product::<usize>();
        let layouts = operand_layouts(h, w, tail, DType::U8);
        let contiguous = &layouts[0].1;
        for invert in [false, true] {
            let (_, packed) =
                large_allocations(mask_bytes, || apply_mask(&image, contiguous, invert));
            for (lm, m) in layouts
                .iter()
                .filter(|(l, _)| matches!(*l, "crop" | "vflip"))
            {
                let (out, count) = large_allocations(mask_bytes, || apply_mask(&image, m, invert));
                assert_eq!(out.shape(), [h, w, 3]);
                assert_eq!(
                    count,
                    packed,
                    "{}-D {lm} mask, invert={invert}: {count} mask-sized allocations, {packed} for the same mask contiguous",
                    2 + tail.len()
                );
            }
        }
    }
}

/// `apply_lut`'s range check and table map read a view where it lies (its
/// `StridePreserving` declaration), which the plugin's copy census
/// cannot measure: its catalogue sample is a two-row palette, and the census
/// images hold values up to 250. Either way the output is the only
/// view-sized allocation: one entry per row through the table map, and a
/// K-entry palette written pixel by pixel (it built K planes and merged them,
/// K + 1 allocations, before its own interleaving pass).
#[test]
fn a_lookup_table_on_a_view_allocates_only_its_output() {
    use view_buffer::ops::LutOp;
    let invert = LutOp {
        table: (0..256).map(|v| vec![f64::from(255 - v)]).collect(),
        out_dtype: DType::U8,
    };
    for (layout, view) in views_u8(3) {
        let bytes = view.shape().iter().product();
        let (out, count) = large_allocations(bytes, || invert.execute(&view).unwrap());
        assert_eq!(out.shape(), view.shape(), "{layout}");
        assert_eq!(count, 1, "{layout}: {count} view-sized allocations");
    }
    let palette = LutOp {
        table: (0..256)
            .map(|v| vec![f64::from(v), 0.0, f64::from(255 - v)])
            .collect(),
        out_dtype: DType::U8,
    };
    for (layout, view) in views_u8(1) {
        let bytes = view.shape().iter().product();
        let (out, count) = large_allocations(bytes, || palette.execute(&view).unwrap());
        assert_eq!(out.shape()[2], 3, "{layout}");
        assert_eq!(count, 1, "{layout}: {count} view-sized allocations");
    }
}

/// A lookup table costs its own entries, not one per possible input value: a
/// 3-entry table on a 4x4 u16 image allocates nothing near the u16 domain
/// (65 536 entries), per row. It used to pad the table to the domain on every
/// call (512 KiB of f64 for `dtype="f64"`).
#[test]
fn a_short_table_on_u16_allocates_no_domain_sized_table() {
    use view_buffer::ops::LutOp;
    let image = ViewBuffer::from_vec_with_shape([0u16, 1, 2, 1].repeat(4), vec![4, 4]);
    for dtype in [DType::U8, DType::F64] {
        let three = LutOp {
            table: vec![vec![10.0], vec![20.0], vec![30.0]],
            out_dtype: dtype,
        };
        // Anything of 4 KiB or more: the image and output are 32 to 128 bytes.
        let (out, count) = large_allocations(4096, || three.execute(&image).unwrap());
        assert_eq!(out.shape(), &[4, 4]);
        assert_eq!(count, 0, "{dtype:?}: {count} table-sized allocations");
    }
}

use view_buffer::ops::filter::BorderMode;
use view_buffer::ops::reduction::Percent;
use view_buffer::ops::Footprint;
use view_buffer::{ImageOp, ImageOpKind, ViewDto};

/// How far a window reaches past a small image is no reason to allocate: a
/// `ksize` or a `width` comes from a column, and one value of it must not take
/// memory for the whole process. (Of `u8` images: a rank filter of a wider
/// dtype holds a window's values, however many.)
#[test]
fn a_window_far_larger_than_the_image_allocates_no_table() {
    let image = ViewBuffer::from_vec((0..48).collect::<Vec<u8>>()).reshape(vec![4, 4, 3]);
    let run = |kind: ImageOpKind| {
        let expr = ViewExpr::new_source(image.clone()).apply_op(ViewDto::Image(ImageOp { kind }));
        let (out, large) = large_allocations(1 << 20, || expr.plan().execute());
        assert_eq!(out.shape(), image.shape());
        large
    };
    let disk = |ksize| ImageOpKind::Dilate {
        ksize,
        iterations: 1,
        footprint: Footprint::Disk,
    };
    assert_eq!(run(disk(20_000_001)), 0, "disk");
    let wide = |height, width| ImageOpKind::RankFilter {
        height,
        width,
        q: Percent::MEDIAN,
        border: BorderMode::Reflect,
    };
    assert_eq!(run(wide(1, 200_001)), 0, "wide");
    assert_eq!(run(wide(200_001, 1)), 0, "tall");
}

/// The exr crate keeps a buffer as large as the largest chunk for each thread that
/// unpacks one. A large chunk is left to a thread that ends, so nothing of its size
/// stays: this one makes room for the picture alone.
#[test]
fn a_large_openexr_chunk_leaves_nothing_behind() {
    use exr::prelude::*;

    // One tile of 12 or 17 MB: that many pixels a side, of 12 bytes.
    for (side, others) in [(1000, 1..9), (1200, 0..1)] {
        let encoding = Encoding {
            compression: Compression::ZIP16,
            blocks: Blocks::Tiles(Vec2(side, side)),
            line_order: LineOrder::Increasing,
        };
        let zeros = SpecificChannels::rgb(|_| (0_f32, 0_f32, 0_f32));
        let layer = Layer::new((side, side), LayerAttributes::default(), encoding, zeros);
        let mut file = std::io::Cursor::new(Vec::new());
        let image = Image::from_layer(layer);
        image.write().to_buffered(&mut file).expect("it is written");
        let decode = || ImageAdapter::decode(file.get_ref()).expect("a sound file");
        let (picture, count) = large_allocations(side * side * 12, decode);
        assert_eq!(picture.shape(), [side, side, 3]);
        assert!(others.contains(&(count - 1)), "{side}: {count}");
    }
}

/// A resize has an image between its two passes. Of a very long one it could be far
/// larger than both that and the resized one.
#[test]
fn a_long_image_is_resized_with_nothing_large_between() {
    let resize = |image: &ViewBuffer, height: u32, width: u32, filter: FilterType| {
        let kind = ImageOpKind::Resize {
            width,
            height,
            filter,
        };
        let op = ViewDto::Image(ImageOp { kind });
        let expr = ViewExpr::new_source(image.clone()).apply_op(op);
        large_allocations(100 << 20, || expr.plan().execute())
    };
    let is_near = |a: ViewBuffer, b: ViewBuffer| {
        let floats = |image: ViewBuffer| image.cast(DType::F64).to_contiguous();
        let (a, b) = (floats(a), floats(b));
        let mut pairs = a.as_slice::<f64>().iter().zip(b.as_slice::<f64>());
        a.shape() == b.shape() && pairs.all(|(a, b)| (a - b).abs() <= 1.0)
    };
    // The bytes of a pixel between the passes: an i16 is resized as an f32.
    for (dtype, channels, pixel) in [
        (DType::U8, 1, 1),
        (DType::U8, 4, 4),
        (DType::U16, 4, 8),
        (DType::I16, 4, 16),
        (DType::F32, 3, 12),
        (DType::F64, 4, 32),
    ] {
        // Between: 600 MiB, or three pixels.
        let long = (600 << 20) / (2000 * pixel);
        let values = (0..long * channels).map(|k| (k % 251) as u8).collect();
        let line = ViewBuffer::from_vec_with_shape(values, vec![long, channels]).cast(dtype);
        let tall = line.clone().reshape(vec![long, 1, channels]);
        let wide = line.reshape(vec![1, long, channels]);
        for &(name, filter) in FilterType::NAMED {
            let what = format!("{dtype:?} x {channels}, {name}");
            let (out, count) = resize(&tall, 3, 2000, filter);
            assert_eq!(
                (out.shape(), count),
                (&[3, 2000, channels][..], 0),
                "{what}"
            );
            let column = out.slice(&[0, 0, 0], &[3, 1, channels]);
            assert!(is_near(column, resize(&tall, 3, 1, filter).0), "{what}");

            let (out, count) = resize(&wide, 2000, 3, filter);
            assert_eq!(
                (out.shape(), count),
                (&[2000, 3, channels][..], 0),
                "{what}"
            );
            let row = out.slice(&[0, 0, 0], &[1, 3, channels]);
            assert!(is_near(row, resize(&wide, 1, 3, filter).0), "{what}");
        }
    }
}

/// The weights of a very long axis are computed for each resize: a copy of them would be
/// kept by every thread.
#[test]
fn the_weights_of_a_long_axis_are_not_kept() {
    // 2.4 million weights of 8 bytes, of 1.6 MB of pixels.
    let image = ViewBuffer::from_vec_with_shape(vec![1_f32; 400_000], vec![400_000, 1, 1]);
    let kind = ImageOpKind::Resize {
        width: 1,
        height: 10,
        filter: FilterType::Lanczos3,
    };
    let expr = ViewExpr::new_source(image).apply_op(ViewDto::Image(ImageOp { kind }));
    for _ in 0..2 {
        let (_, count) = large_allocations(16 << 20, || expr.clone().plan().execute());
        assert_eq!(count, 1, "the weights, and no copy");
    }
}

/// Where the system refuses the memory, a gray image as RGB is an error. (An allocation
/// that cannot give one would end this process.)
#[test]
fn a_gray_image_as_rgb_needs_no_more_memory_than_there_is() {
    let gray = flat_u8(1);
    let turned = gray.permute(&[1, 0, 2]);
    let with_alpha = flat_u8(2);
    let to_rgb = |image: &ViewBuffer, refused: usize| {
        REFUSED.with(|most| most.set(refused));
        let rgb = ImageAdapter::to_rgb(image.clone());
        REFUSED.with(|most| most.set(usize::MAX));
        rgb.map(|rgb| rgb.shape().to_vec())
    };
    for image in [&gray, &turned, &with_alpha] {
        assert_eq!(to_rgb(image, usize::MAX), Ok(vec![H, W, 3]));
        let error = to_rgb(image, H * W * 3).expect_err("no room for three channels");
        assert!(error.contains("as RGB"), "{error}");
        // A packed plane of the ones that are not.
        let is_packed = to_rgb(image, H * W).is_err();
        assert!(is_packed);
    }
}

/// A TIFF that says it has `side` rows and columns, in one strip of 64 bytes: RGB and a band
/// that nothing names, in PackBits by the horizontal predictor.
fn tiff_that_claims(side: u32) -> Vec<u8> {
    let tags: [(u16, u16, u32); 11] = [
        (256, 4, side),  // ImageWidth
        (257, 4, side),  // ImageLength
        (258, 3, 8),     // BitsPerSample
        (259, 3, 32773), // Compression
        (262, 3, 2),     // PhotometricInterpretation
        (273, 4, 8),     // StripOffsets
        (277, 3, 4),     // SamplesPerPixel
        (278, 4, side),  // RowsPerStrip
        (279, 4, 64),    // StripByteCounts
        (317, 3, 2),     // Predictor
        (338, 3, 0),     // ExtraSamples
    ];
    let mut file = [&b"II*\0"[..], &72u32.to_le_bytes(), &[0; 64]].concat();
    file.extend((tags.len() as u16).to_le_bytes());
    for (tag, kind, value) in tags {
        file.extend(tag.to_le_bytes());
        file.extend(kind.to_le_bytes());
        file.extend(1u32.to_le_bytes());
        file.extend(value.to_le_bytes());
    }
    file.extend([0; 4]);
    file
}

/// Room for what a file only claims, 201 MB for this image and 268 for its strip, is zeros of
/// the system. They take no memory before something is read into them, so that many damaged
/// rows at once do not fill it.
#[test]
fn what_a_tiff_claims_is_not_written_before_it_is_read() {
    let file = tiff_that_claims(8192);
    ZEROED.with(|c| c.set(0));
    let (image, count) = large_allocations(1 << 20, || ImageAdapter::decode(&file));
    assert!(image.is_err());
    assert_eq!((count, ZEROED.with(Cell::get)), (2, 2));
}
