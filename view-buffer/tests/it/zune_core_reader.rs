//! The vendored zune-core's in-memory reader (vendor/zune-core/VENDORED.md).
//!
//! Its `ZCursor` reads through its own `std` implementation, zune-core
//! 0.5.0's, rather than zune-core 0.5.4's generic `BufRead + Seek` one, which
//! cost every JPEG decode about 13%. Three things must hold:
//!
//! - the patch is in effect: re-vendoring stock zune-core makes `ZCursor`
//!   `BufRead` again, and its decodes slow again without failing anything
//!   else, so that is what [`zcursor_reads_through_its_own_implementation`]
//!   checks;
//! - within the data it changes nothing but speed: every `ZReader` operation
//!   on a `ZCursor` that reads no further than the data's end gives the
//!   result and the position the generic implementation gives.
//!   `std::io::Cursor` is `BufRead + Seek`, so a `ZReader` over one runs
//!   exactly that generic code: the reference the property test holds
//!   `ZCursor` to, on random data and random sequences of reads, peeks and
//!   seeks, up to the first that would read past the end;
//! - past the end it is zune-core 0.5.0's reader, as polars-cv 0.42.0
//!   shipped it, which differs from the generic one there (a different
//!   error, a position that moves on): pinned case by case in
//!   [`zcursor_past_the_end_is_zune_core_0_5_0s`].

use std::io::Cursor;

use proptest::prelude::*;
use zune_jpeg::zune_core::bytestream::{ZByteIoError, ZByteReaderTrait, ZCursor, ZReader};

/// Whether `T` is `std::io::BufRead`, decided at compile time by method
/// resolution on a `&Probe<T>` receiver: the `Probe<T>` impl (whose `&self`
/// is that receiver) is found first and only exists when `T` is `BufRead`;
/// otherwise the autoref'd `&Probe<T>` impl answers.
struct Probe<T>(std::marker::PhantomData<T>);
trait IsBufRead {
    fn is_bufread(&self) -> bool {
        true
    }
}
impl<T: std::io::BufRead> IsBufRead for Probe<T> {}
trait NotBufRead {
    fn is_bufread(&self) -> bool {
        false
    }
}
impl<T> NotBufRead for &Probe<T> {}

#[test]
#[expect(
    clippy::needless_borrow,
    reason = "the probe's `&` selects the impl: without it the fallback never applies"
)]
fn the_probe_tells_bufread_apart() {
    // A probe that always answers one way would pass the test below for the
    // wrong reason.
    assert!((&Probe::<Cursor<&[u8]>>(std::marker::PhantomData)).is_bufread());
    assert!(!(&Probe::<Vec<u8>>(std::marker::PhantomData)).is_bufread());
}

#[test]
fn zcursor_reads_through_its_own_implementation() {
    // Stock zune-core >= 0.5.1 makes `ZCursor` `BufRead`, which routes it
    // through the generic reader: the vendored copy's patch is gone.
    assert!(
        !(&Probe::<ZCursor<&[u8]>>(std::marker::PhantomData)).is_bufread(),
        "ZCursor is std::io::BufRead: the vendored zune-core's fast reader \
         (vendor/zune-core/VENDORED.md) is not in effect"
    );
}

/// One `ZReader` operation.
#[derive(Debug, Clone)]
enum Op {
    ReadU8,
    ReadU8Err,
    Fixed4Err,
    Fixed4Zero,
    Fixed1Err,
    U16BeErr,
    U32Le,
    U64BeErr,
    Exact(usize),
    Bytes(usize),
    PeekAt(usize, usize),
    Skip(usize),
    Rewind(usize),
    SetPosition(usize),
    Eof,
    Position,
    ReadAll,
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        4 => Just(Op::ReadU8),
        2 => Just(Op::ReadU8Err),
        3 => Just(Op::Fixed4Err),
        2 => Just(Op::Fixed4Zero),
        1 => Just(Op::Fixed1Err),
        1 => Just(Op::U16BeErr),
        1 => Just(Op::U32Le),
        1 => Just(Op::U64BeErr),
        1 => (0usize..12).prop_map(Op::Exact),
        1 => (0usize..12).prop_map(Op::Bytes),
        1 => (0usize..40, 0usize..12).prop_map(|(p, n)| Op::PeekAt(p, n)),
        1 => (0usize..12).prop_map(Op::Skip),
        1 => (0usize..12).prop_map(Op::Rewind),
        1 => (0usize..40).prop_map(Op::SetPosition),
        1 => Just(Op::Eof),
        1 => Just(Op::Position),
        1 => Just(Op::ReadAll),
    ]
}

/// An error as far as callers can tell them apart: `NotEnoughBytes` carries
/// counts that decoders act on, and `is_recoverable_eof` drives retries.
fn err(e: &ZByteIoError) -> String {
    match e {
        ZByteIoError::NotEnoughBytes(found, wanted) => format!("short {found}/{wanted}"),
        other => format!("err recoverable={}", other.is_recoverable_eof()),
    }
}

fn show<T: std::fmt::Debug>(r: Result<T, ZByteIoError>) -> String {
    match r {
        Ok(v) => format!("ok {v:?}"),
        Err(e) => err(&e),
    }
}

/// One operation's result and the position after it.
fn step<T: ZByteReaderTrait>(reader: &mut ZReader<T>, op: &Op) -> String {
    let out = match op {
        Op::ReadU8 => format!("ok {}", reader.read_u8()),
        Op::ReadU8Err => show(reader.read_u8_err()),
        Op::Fixed4Err => show(reader.read_fixed_bytes_or_error::<4>()),
        Op::Fixed4Zero => format!("ok {:?}", reader.read_fixed_bytes_or_zero::<4>()),
        Op::Fixed1Err => show(reader.read_fixed_bytes_or_error::<1>()),
        Op::U16BeErr => show(reader.get_u16_be_err()),
        Op::U32Le => format!("ok {}", reader.get_u32_le()),
        Op::U64BeErr => show(reader.get_u64_be_err()),
        Op::Exact(n) => {
            let mut buf = vec![0xAA; *n];
            let r = reader.read_exact_bytes(&mut buf);
            format!("{} {buf:?}", show(r))
        }
        Op::Bytes(n) => {
            let mut buf = vec![0xAA; *n];
            let r = reader.read_bytes(&mut buf);
            format!("{} {buf:?}", show(r))
        }
        Op::PeekAt(p, n) => show(reader.peek_at(*p, *n).map(<[u8]>::to_vec)),
        Op::Skip(n) => show(reader.skip(*n)),
        Op::Rewind(n) => show(reader.rewind(*n)),
        Op::SetPosition(n) => show(reader.set_position(*n)),
        Op::Eof => show(reader.eof()),
        Op::Position => show(reader.position()),
        Op::ReadAll => {
            let mut sink = Vec::new();
            let r = reader.read_all(&mut sink);
            format!("{} {sink:?}", show(r))
        }
    };
    format!("{op:?} -> {out} @ {}", show(reader.position()))
}

/// Whether `op` at `position` reads no further than the end of `len` bytes
/// (and rewinds no further than the start): where the two readers agree.
fn within(op: &Op, position: usize, len: usize) -> bool {
    let reads = |n: usize| position + n <= len;
    match op {
        Op::ReadU8 | Op::ReadU8Err | Op::Fixed1Err => reads(1),
        Op::Fixed4Err | Op::Fixed4Zero | Op::U32Le => reads(4),
        Op::U16BeErr => reads(2),
        Op::U64BeErr => reads(8),
        Op::Exact(n) | Op::Bytes(n) => reads(*n),
        Op::PeekAt(p, n) => reads(p + n),
        Op::ReadAll => reads(0),
        Op::Rewind(n) => *n <= position,
        Op::Skip(_) | Op::SetPosition(_) | Op::Eof | Op::Position => true,
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]

    #[test]
    fn zcursor_matches_the_generic_reader_within_the_data(
        data in proptest::collection::vec(any::<u8>(), 0..48),
        ops in proptest::collection::vec(op(), 1..48),
    ) {
        let mut fast = ZReader::new(ZCursor::new(data.as_slice()));
        let mut generic = ZReader::new(Cursor::new(data.as_slice()));
        for op in &ops {
            let position = fast.position().unwrap() as usize;
            if !within(op, position, data.len()) {
                break;
            }
            prop_assert_eq!(step(&mut fast, op), step(&mut generic, op));
        }
    }
}

/// A `ZReader` over three bytes, at `position`.
fn at(position: usize) -> ZReader<ZCursor<&'static [u8]>> {
    let mut reader = ZReader::new(ZCursor::new(&[1u8, 2, 3][..]));
    reader.set_position(position).unwrap();
    reader
}

#[test]
fn zcursor_past_the_end_is_zune_core_0_5_0s() {
    // A byte past the end reads as 0, and the position moves on regardless.
    let mut r = at(3);
    assert_eq!(r.read_u8(), 0);
    assert_eq!(r.position().unwrap(), 4);

    // A fixed-size read that does not fit is a `Generic` error, not a
    // recoverable EOF, and reads nothing.
    let mut r = at(1);
    assert!(matches!(
        r.read_fixed_bytes_or_error::<4>(),
        Err(ZByteIoError::Generic(_))
    ));
    assert!(matches!(r.read_u8_err(), Ok(2)));
    let mut r = at(3);
    assert!(matches!(r.read_u8_err(), Err(ZByteIoError::Generic(_))));
    assert_eq!(r.position().unwrap(), 3);

    // Its no-error form gives zeros and reads nothing either.
    let mut r = at(1);
    assert_eq!(r.read_fixed_bytes_or_zero::<4>(), [0; 4]);
    assert_eq!(r.position().unwrap(), 1);

    // An exact read that does not fit: the counts, nothing read.
    let mut r = at(1);
    let mut buf = [0u8; 3];
    assert!(matches!(
        r.read_exact_bytes(&mut buf),
        Err(ZByteIoError::NotEnoughBytes(2, 3))
    ));
    assert_eq!(r.position().unwrap(), 1);

    // A plain read takes what there is.
    let mut r = at(1);
    let mut buf = [0u8; 3];
    assert_eq!(r.read_bytes(&mut buf).unwrap(), 2);
    assert_eq!(buf, [2, 3, 0]);

    // A rewind past the start is a `SeekError` and does not move.
    let mut r = at(1);
    assert!(matches!(r.rewind(2), Err(ZByteIoError::SeekError(_))));
    assert_eq!(r.position().unwrap(), 1);

    // Reading the rest from past the end is an error.
    let mut r = at(5);
    assert!(r.read_all(&mut Vec::new()).is_err());
}
