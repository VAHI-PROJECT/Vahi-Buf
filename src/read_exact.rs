//! Extension trait for exact reads with bounds.

#[cfg(feature = "std")]
extern crate std;

use crate::{BoundedReader, Error, Result};
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
#[cfg(feature = "std")]
use std::io;

/// Extension trait for reading exact byte counts with bounds checking.
///
/// Unlike `io::Read::read_exact`, this returns the actual number of bytes
/// read (which may be less than requested if the bound is hit) rather than
/// returning an error on short reads.
pub trait ReadExactExt {
    /// Read exactly `buf.len()` bytes, or until the bound is exhausted.
    ///
    /// Returns the number of bytes actually read. If this is less than
    /// `buf.len()`, the bound was hit (or EOF reached).
    fn read_exact_bounded(&mut self, buf: &mut [u8]) -> Result<usize>;

    /// Read exactly `n` bytes into a new buffer (requires `alloc`).
    #[cfg(feature = "alloc")]
    fn read_exact_bounded_vec(&mut self, n: usize) -> Result<Vec<u8>>;

    /// Read exactly `n` bytes, error if fewer available.
    fn read_exact_or_eof(&mut self, buf: &mut [u8]) -> Result<()>;

    /// Skip exactly `n` bytes, error if bound exhausted.
    fn skip_exact(&mut self, n: usize) -> Result<()>;
}

impl ReadExactExt for BoundedReader<'_> {
    fn read_exact_bounded(&mut self, buf: &mut [u8]) -> Result<usize> {
        let to_read = buf.len().min(self.remaining());
        if to_read == 0 {
            return Ok(0);
        }
        let start = self.consumed();
        self.consume(to_read)?;
        buf[..to_read].copy_from_slice(&self.buffer()[start..self.consumed()]);
        Ok(to_read)
    }

    #[cfg(feature = "alloc")]
    fn read_exact_bounded_vec(&mut self, n: usize) -> Result<Vec<u8>> {
        let to_read = n.min(self.remaining());
        let mut vec = Vec::with_capacity(to_read);
        let start = self.consumed();
        self.consume(to_read)?;
        vec.extend_from_slice(&self.buffer()[start..self.consumed()]);
        Ok(vec)
    }

    fn read_exact_or_eof(&mut self, buf: &mut [u8]) -> Result<()> {
        if buf.len() > self.remaining() {
            return Err(Error::UnexpectedEof);
        }
        let start = self.consumed();
        self.consume(buf.len())?;
        buf.copy_from_slice(&self.buffer()[start..self.consumed()]);
        Ok(())
    }

    fn skip_exact(&mut self, n: usize) -> Result<()> {
        if n > self.remaining() {
            return Err(Error::BoundExceeded);
        }
        self.consume(n)
    }
}

/// Extension for `io::Read` to add bounded exact reads (std only).
///
/// This is provided for convenience but note that `std::io::Read::read_exact`
/// already exists in the standard library. This trait exists primarily for
/// consistency with the `ReadExactExt` trait for `BoundedReader`.
#[cfg(feature = "std")]
#[doc(hidden)]
#[allow(dead_code)]
pub trait ReadExactExtIo: io::Read {
    /// Read exactly `buf.len()` bytes, returning an error on short read.
    fn read_exact(&mut self, buf: &mut [u8]) -> io::Result<()> {
        let mut total = 0;
        while total < buf.len() {
            match self.read(&mut buf[total..]) {
                Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "early EOF")),
                Ok(n) => total += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

#[cfg(feature = "std")]
impl<R: io::Read + ?Sized> ReadExactExtIo for R {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BoundedReader;

    #[test]
    fn read_exact_bounded_full() {
        let data = b"hello world";
        let mut r = BoundedReader::new(data, 20);
        let mut buf = [0u8; 5];
        let n = r.read_exact_bounded(&mut buf).unwrap();
        assert_eq!(n, 5);
        assert_eq!(&buf, b"hello");
    }

    #[test]
    fn read_exact_bounded_partial() {
        let data = b"hi";
        let mut r = BoundedReader::new(data, 10);
        let mut buf = [0u8; 5];
        let n = r.read_exact_bounded(&mut buf).unwrap();
        assert_eq!(n, 2);
        assert_eq!(&buf[..2], b"hi");
    }

    #[test]
    fn read_exact_or_eof_ok() {
        let data = b"hello";
        let mut r = BoundedReader::new(data, 10);
        let mut buf = [0u8; 5];
        r.read_exact_or_eof(&mut buf).unwrap();
        assert_eq!(&buf, b"hello");
    }

    #[test]
    fn read_exact_or_eof_fails() {
        let data = b"hi";
        let mut r = BoundedReader::new(data, 10);
        let mut buf = [0u8; 5];
        assert!(matches!(
            r.read_exact_or_eof(&mut buf),
            Err(Error::UnexpectedEof)
        ));
    }

    #[test]
    fn skip_exact() {
        let data = b"hello world";
        let mut r = BoundedReader::new(data, 20);
        r.skip_exact(6).unwrap();
        assert_eq!(r.read_u8().unwrap(), b'w');
    }

    #[test]
    fn skip_exact_fails() {
        let data = b"hi";
        let mut r = BoundedReader::new(data, 10);
        assert!(matches!(r.skip_exact(5), Err(Error::BoundExceeded)));
    }
}
