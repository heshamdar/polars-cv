//! What a crop says it reads (`ViewOp::reads`) is all it reads: moved into
//! that part of its input (`ViewOp::moved_to`), or into any larger one, it gives what
//! it gives in the whole.
//!
//! A decode makes no more of an image than its crops say, so a pixel read
//! outside of that would be read from the wrong place, or not be there. The
//! same goes for the side of a stored image that a window of the turned one
//! comes from (`ImageAdapter::stored_window`).

use std::ops::Range;

use view_buffer::ops::view::ViewOp;
use view_buffer::{ImageAdapter, ViewBuffer, ViewExpr};

use crate::random::Random;

/// An image whose every element is different, or nearly.
fn image(shape: [usize; 3]) -> ViewBuffer {
    let elements = 0..shape.iter().product::<usize>();
    let values: Vec<u16> = elements.map(|at| at as u16).collect();
    ViewBuffer::from_vec_with_shape(values, shape.to_vec())
}

/// What `op` gives, or why it refuses.
fn apply(input: &ViewBuffer, op: &ViewOp) -> Result<(Vec<usize>, Vec<u16>), String> {
    let expr = ViewExpr::new_source(input.clone()).try_apply_op(op.clone().into());
    let out = expr.map_err(|e| e.to_string())?.plan().execute();
    let out = out.to_contiguous();
    Ok((out.shape().to_vec(), out.as_slice::<u16>().to_vec()))
}

fn part(input: &ViewBuffer, [rows, columns]: &[Range<usize>; 2]) -> ViewBuffer {
    input
        .slice(
            &[rows.start, columns.start, 0],
            &[rows.end, columns.end, usize::MAX],
        )
        .to_contiguous()
}

/// A crop of any kind, often reaching past an edge of a `size` by `size` image.
fn random_crop(random: &mut Random, size: usize) -> ViewOp {
    let most = size as i32;
    let extent = |random: &mut Random| match random.below(5) {
        0 => None,
        1 => Some(random.below(size + 4) as u32),
        _ => Some(1 + random.below(size / 2) as u32),
    };
    let (height, width) = (extent(random), extent(random));
    let (top, left) = (random.within(most), random.within(most));
    let (signed, unsigned) = (i64::from, |at: i32| at.unsigned_abs());
    match random.below(4) {
        0 => ViewOp::Crop {
            top: unsigned(top),
            left: unsigned(left),
            height,
            width,
        },
        1 => ViewOp::CropClip {
            top: signed(top),
            left: signed(left),
            height,
            width,
        },
        2 => ViewOp::CropPad {
            top: signed(top),
            left: signed(left),
            height: height.unwrap_or(3),
            width: width.unwrap_or(3),
            value: 9.0,
        },
        _ => {
            let clip = random.below(2) == 0;
            let place = |at: i32| {
                if clip {
                    signed(at)
                } else {
                    i64::from(unsigned(at))
                }
            };
            ViewOp::CropHalo {
                top: place(top),
                left: place(left),
                height,
                width,
                clip,
                halo: random.below(5) as u32,
            }
        }
    }
}

#[test]
fn a_crop_reads_what_it_says() {
    let mut random = Random(1);
    let (mut read, mut refused, mut empty) = ([0; 4], 0, 0);
    for _ in 0..20_000 {
        let shape = [
            1 + random.below(12),
            1 + random.below(12),
            1 + random.below(3),
        ];
        let whole = image(shape);
        let op = random_crop(&mut random, 12);
        assert!(op.is_crop());
        let want = apply(&whole, &op);
        let Some(reads) = op.reads(&shape) else {
            match want {
                Err(_) => refused += 1,
                // All of a padded crop outside, or a crop of no size.
                Ok(_) => empty += 1,
            }
            continue;
        };
        let want = want.expect("a crop that reads is not refused");
        // The part itself, and one with more around it, as crops that share a
        // decode have.
        let more = [0, 1].map(|axis| {
            let Range { start, end } = reads[axis];
            random.below(start + 1)..end + random.below(shape[axis] - end + 1)
        });
        for window in [&reads, &more] {
            let moved = op.moved_to([window[0].start, window[1].start]);
            let got = apply(&part(&whole, window), &moved.expect("a crop moves"));
            assert_eq!(got.as_ref(), Ok(&want), "{op:?} of {shape:?} in {window:?}");
        }
        let kind = match op {
            ViewOp::Crop { .. } => 0,
            ViewOp::CropClip { .. } => 1,
            ViewOp::CropPad { .. } => 2,
            _ => 3,
        };
        read[kind] += 1;
    }
    assert!(read.iter().all(|&kind| kind > 300), "{read:?}");
    assert!(refused > 1000 && empty > 100, "{refused} {empty}");
}

/// It reads no more than it has to: without the first or the last row or
/// column of what it says, a crop gives something else, or refuses.
#[test]
fn a_crop_says_no_more_than_it_reads() {
    let mut random = Random(2);
    let mut seen = 0;
    for _ in 0..2000 {
        let shape = [2 + random.below(10), 2 + random.below(10), 1];
        let whole = image(shape);
        let op = random_crop(&mut random, 10);
        let Some(reads) = op.reads(&shape) else {
            continue;
        };
        let want = apply(&whole, &op).unwrap();
        for axis in [0, 1] {
            if reads[axis].len() < 2 {
                continue;
            }
            let mut fewer = [reads.clone(), reads.clone()];
            fewer[0][axis].start += 1;
            fewer[1][axis].end -= 1;
            for window in fewer {
                // Placed where the part would be if it were all there.
                let blank = image(shape);
                let mut holes = vec![u16::MAX; shape[0] * shape[1]];
                for row in window[0].clone() {
                    for column in window[1].clone() {
                        let at = row * shape[1] + column;
                        holes[at] = blank.as_slice::<u16>()[at];
                    }
                }
                let holed = ViewBuffer::from_vec_with_shape(holes, shape.to_vec());
                assert_ne!(apply(&holed, &op).unwrap(), want, "{op:?} of {shape:?}");
                seen += 1;
            }
        }
    }
    assert!(seen > 1000, "{seen}");
}

/// A crop that is refused for its size reads nothing, however large it is.
#[test]
fn a_crop_too_large_to_make_reads_nothing() {
    for (height, width) in [(u32::MAX, 200), (200, u32::MAX), (u32::MAX, u32::MAX)] {
        let op = ViewOp::CropPad {
            top: -5,
            left: -5,
            height,
            width,
            value: 0.0,
        };
        assert_eq!(op.reads(&[50, 60, 3]), None, "{height}x{width}");
    }
}

#[test]
fn no_other_view_op_is_a_crop() {
    let others = [
        ViewOp::Rotate90,
        ViewOp::flip(&[0]),
        ViewOp::transpose(&[1, 0, 2]),
        ViewOp::Slice {
            start: vec![1, 1, 0],
            end: vec![3, 3, 3],
        },
    ];
    for op in others {
        assert!(!op.is_crop());
        assert_eq!(op.reads(&[4, 4, 3]), None, "{op:?}");
        assert_eq!(op.moved_to([1, 1]), None, "{op:?}");
    }
}

/// A window of a turned image is the turned part of the stored one.
#[test]
fn a_window_of_a_turned_image_is_stored_there() {
    let mut random = Random(3);
    for at in 0..2000 {
        let tag = (at % 10) as u8;
        let size = [1 + random.below(9), 1 + random.below(9)];
        let stored = image([size[0], size[1], 2]);
        let turned = ImageAdapter::oriented(stored.clone(), tag);
        let shown = ImageAdapter::oriented_size(size, tag);
        assert_eq!(turned.shape()[..2], shown, "tag {tag}");
        let window = shown.map(|size| {
            let (a, b) = (random.below(size), random.below(size));
            a.min(b)..a.max(b) + 1
        });
        let own = ImageAdapter::stored_window(window.clone(), size, tag);
        let got = ImageAdapter::oriented(part(&stored, &own), tag).to_contiguous();
        let want = part(&turned, &window);
        assert_eq!(got.shape(), want.shape(), "tag {tag}");
        assert_eq!(got.as_slice::<u16>(), want.as_slice::<u16>(), "tag {tag}");
    }
}
