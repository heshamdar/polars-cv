//! Fuzz target: the VIEW blob parser and the buffer built from an accepted blob.
//!
//! Contract: arbitrary bytes give `Err` or `Ok`, never a panic or undefined
//! behaviour, and every element of an accepted buffer is readable. The blob is
//! untrusted column data (`view_buffer::protocol::parse_blob`).
#![no_main]

use libfuzzer_sys::fuzz_target;
use view_buffer::{parse_blob, ViewBuffer};

fuzz_target!(|data: &[u8]| {
    let parsed = parse_blob(data);
    let built = ViewBuffer::from_blob(data);
    // One parser: the buffer constructor accepts exactly what it accepts.
    assert_eq!(parsed.is_ok(), built.is_ok());
    if let Ok(buffer) = built {
        // Reading every element, through the strides the header declared.
        let flat = buffer.to_contiguous();
        // What it holds serialises to a blob the parser accepts again.
        assert!(parse_blob(&flat.to_blob()).is_ok());
    }
});
