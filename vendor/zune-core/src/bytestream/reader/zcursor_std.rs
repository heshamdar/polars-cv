#![cfg(feature = "std")]
//! `ZCursor`'s reader under `std` (polars-cv vendoring).
//!
//! Upstream 0.5.1 made `ZCursor` `std::io::BufRead`, so under `std` it read
//! through the generic `BufRead + Seek` implementation: a `read` call, a copy
//! loop and an error path for every byte and every 4-byte bit-buffer refill
//! of a JPEG scan, about 13% of a full decode. This gives it back direct
//! slice access for the common case of each call. Every other case (end of
//! data, a short read, a seek, an error) runs exactly what the generic
//! implementation runs, so results, positions and errors are unchanged.
use std::io::{Read, Seek};

use crate::bytestream::{ZByteIoError, ZByteReaderTrait, ZCursor, ZSeekFrom};

impl<T: AsRef<[u8]>> ZByteReaderTrait for ZCursor<T> {
    #[inline(always)]
    fn read_byte_no_error(&mut self) -> u8 {
        // The generic implementation reads into a one-byte array: the byte,
        // or 0 without moving at the end of the data.
        match self.stream.as_ref().get(self.position) {
            Some(&byte) => {
                self.position += 1;
                byte
            }
            None => 0
        }
    }

    #[inline(always)]
    fn read_exact_bytes(&mut self, buf: &mut [u8]) -> Result<(), ZByteIoError> {
        // The generic loop's outcome: all of it, or nothing read and
        // `NotEnoughBytes(available, wanted)`.
        let bytes_read = self.read_bytes_impl(buf)?;
        if bytes_read != buf.len() {
            self.rewind(bytes_read);
            return Err(ZByteIoError::NotEnoughBytes(bytes_read, buf.len()));
        }
        Ok(())
    }

    #[inline(always)]
    fn read_const_bytes<const N: usize>(&mut self, buf: &mut [u8; N]) -> Result<(), ZByteIoError> {
        let position = self.position;
        if let Some(bytes) = self
            .stream
            .as_ref()
            .get(position..position.saturating_add(N))
        {
            buf.copy_from_slice(bytes);
            self.position = position + N;
            return Ok(());
        }
        self.read_exact_bytes(buf)
    }

    #[inline(always)]
    fn read_const_bytes_no_error<const N: usize>(&mut self, buf: &mut [u8; N]) {
        let position = self.position;
        if let Some(bytes) = self
            .stream
            .as_ref()
            .get(position..position.saturating_add(N))
        {
            buf.copy_from_slice(bytes);
            self.position = position + N;
            return;
        }
        let _ = self.read_bytes_impl(buf);
    }

    #[inline(always)]
    fn read_bytes(&mut self, buf: &mut [u8]) -> Result<usize, ZByteIoError> {
        self.read_bytes_impl(buf)
    }

    #[inline(always)]
    fn peek_bytes(&mut self, buf: &mut [u8]) -> Result<usize, ZByteIoError> {
        self.peek_bytes_impl(buf)
    }

    #[inline(always)]
    fn peek_exact_bytes(&mut self, buf: &mut [u8]) -> Result<(), ZByteIoError> {
        self.read_exact_bytes(buf)?;
        self.rewind(buf.len());
        Ok(())
    }

    #[inline(always)]
    fn z_seek(&mut self, from: ZSeekFrom) -> Result<u64, ZByteIoError> {
        // Through `std::io::Seek`, as the generic implementation, so a bad
        // seek is the same `StdIoError`.
        self.seek(from.to_std_seek()).map_err(ZByteIoError::from)
    }

    #[inline(always)]
    fn is_eof(&mut self) -> Result<bool, ZByteIoError> {
        Ok(self.position >= self.stream.as_ref().len())
    }

    #[inline(always)]
    fn z_position(&mut self) -> Result<u64, ZByteIoError> {
        Ok(self.position as u64)
    }

    #[inline(always)]
    fn read_remaining(&mut self, sink: &mut Vec<u8>) -> Result<usize, ZByteIoError> {
        self.read_to_end(sink).map_err(ZByteIoError::from)
    }
}
