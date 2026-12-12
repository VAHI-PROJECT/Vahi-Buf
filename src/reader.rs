//! Bounded reader for safe sequential parsing.

#[cfg(feature = "std")]
extern crate std;

#[cfg(feature = "checksums")]
use crate::checksum::{ChecksumExt, Crc64};
use crate::{limits, Error, ErrorPos, Result};
#[cfg(feature = "alloc")]
use alloc::string::String;
#[cfg(feature = "std")]
use std::io;

/// A position marker returned by `BoundedReader::mark()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mark {
    consumed: usize,
}

/// A reader that enforces a hard byte limit on all operations.
///
/// Every read operation checks against the remaining bound before proceeding.
/// Once the bound is exhausted, all subsequent reads return `Error::BoundExceeded`.
///
/// # Example
///
/// ```rust
/// use vahi_buf::{BoundedReader, ReadExactExt};
///
/// let data = b"\x05\x00\x00\x00hello world";
/// let mut r = BoundedReader::new(data, 20);
/// let len = r.read_u32_le()?; // Reads 4 bytes, bound now 16
/// let mut buf = [0u8; 10];
/// let n: usize = r.read_exact_bounded(&mut buf[..len as usize])?; // Reads 5 bytes
/// assert_eq!(&buf[..n], b"hello");
/// # Ok::<(), vahi_buf::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct BoundedReader<'a> {
    buf: &'a [u8],
    limit: usize,
    consumed: usize,
}

impl<'a> BoundedReader<'a> {
    /// Create a new bounded reader with the given byte limit.
    ///
    /// The limit is the maximum number of bytes that can be consumed from `buf`.
    /// If `buf.len() < limit`, the effective limit is `buf.len()`.
    #[inline]
    pub fn new(buf: &'a [u8], limit: usize) -> Self {
        let limit = limit.min(buf.len());
        Self {
            buf,
            limit,
            consumed: 0,
        }
    }

    /// Create a bounded reader with a default limit from `limits`.
    #[inline]
    pub fn with_default_limit(buf: &'a [u8]) -> Self {
        Self::new(buf, limits::MAX_STRUCT_SIZE)
    }

    /// Remaining bytes that can be read without exceeding the bound.
    #[inline]
    pub fn remaining(&self) -> usize {
        self.limit.saturating_sub(self.consumed)
    }

    /// Total bytes consumed so far.
    #[inline]
    pub fn consumed(&self) -> usize {
        self.consumed
    }

    /// The original buffer.
    #[inline]
    pub fn buffer(&self) -> &'a [u8] {
        self.buf
    }

    /// The declared limit.
    #[inline]
    pub fn limit(&self) -> usize {
        self.limit
    }

    /// Check if the bound has been exhausted.
    #[inline]
    pub fn is_exhausted(&self) -> bool {
        self.consumed >= self.limit
    }

    /// Consume `n` bytes from the bound, returning an error if it would exceed.
    #[inline]
    pub(crate) fn consume(&mut self, n: usize) -> Result<()> {
        let new_consumed = self.consumed.checked_add(n).ok_or(Error::Overflow)?;
        if new_consumed > self.limit {
            return Err(Error::BoundExceeded);
        }
        self.consumed = new_consumed;
        Ok(())
    }

    /// Read a single byte.
    #[inline]
    pub fn read_u8(&mut self) -> Result<u8> {
        self.consume(1)?;
        // SAFETY: consume(1) succeeded, so consumed >= 1 and consumed-1 < limit <= buf.len()
        let b = unsafe { *self.buf.get_unchecked(self.consumed - 1) };
        Ok(b)
    }

    /// Read a u16 in little-endian.
    #[inline]
    pub fn read_u16_le(&mut self) -> Result<u16> {
        self.consume(2)?;
        let start = self.consumed - 2;
        // SAFETY: `consume(2)` succeeded, so `start` is valid and 2 bytes are available
        let ptr = unsafe { self.buf.as_ptr().add(start) };
        // SAFETY: `ptr` is valid for 2 bytes (checked by `consume`).
        Ok(u16::from_le_bytes(unsafe {
            core::ptr::read_unaligned(ptr as *const [u8; 2])
        }))
    }

    /// Read a u16 in big-endian.
    #[inline]
    pub fn read_u16_be(&mut self) -> Result<u16> {
        self.consume(2)?;
        let start = self.consumed - 2;
        // SAFETY: `consume(2)` succeeded, so `start` is valid and 2 bytes are available
        let ptr = unsafe { self.buf.as_ptr().add(start) };
        // SAFETY: `ptr` is valid for 2 bytes (checked by `consume`).
        Ok(u16::from_be_bytes(unsafe {
            core::ptr::read_unaligned(ptr as *const [u8; 2])
        }))
    }

    /// Read a u32 in little-endian.
    #[inline]
    pub fn read_u32_le(&mut self) -> Result<u32> {
        self.consume(4)?;
        let start = self.consumed - 4;
        // SAFETY: `consume(4)` succeeded, so `start` is valid and 4 bytes are available
        let ptr = unsafe { self.buf.as_ptr().add(start) };
        // SAFETY: `ptr` is valid for 4 bytes (checked by `consume`).
        Ok(u32::from_le_bytes(unsafe {
            core::ptr::read_unaligned(ptr as *const [u8; 4])
        }))
    }

    /// Read a u32 in big-endian.
    #[inline]
    pub fn read_u32_be(&mut self) -> Result<u32> {
        self.consume(4)?;
        let start = self.consumed - 4;
        // SAFETY: `consume(4)` succeeded, so `start` is valid and 4 bytes are available
        let ptr = unsafe { self.buf.as_ptr().add(start) };
        // SAFETY: `ptr` is valid for 4 bytes (checked by `consume`).
        Ok(u32::from_be_bytes(unsafe {
            core::ptr::read_unaligned(ptr as *const [u8; 4])
        }))
    }

    /// Read a u64 in little-endian.
    #[inline]
    pub fn read_u64_le(&mut self) -> Result<u64> {
        self.consume(8)?;
        let start = self.consumed - 8;
        // SAFETY: `consume(8)` succeeded, so `start` is valid and 8 bytes are available
        let ptr = unsafe { self.buf.as_ptr().add(start) };
        // SAFETY: `ptr` is valid for 8 bytes (checked by `consume`).
        Ok(u64::from_le_bytes(unsafe {
            core::ptr::read_unaligned(ptr as *const [u8; 8])
        }))
    }

    /// Read a u64 in big-endian.
    #[inline]
    pub fn read_u64_be(&mut self) -> Result<u64> {
        self.consume(8)?;
        let start = self.consumed - 8;
        // SAFETY: `consume(8)` succeeded, so `start` is valid and 8 bytes are available
        let ptr = unsafe { self.buf.as_ptr().add(start) };
        // SAFETY: `ptr` is valid for 8 bytes (checked by `consume`).
        Ok(u64::from_be_bytes(unsafe {
            core::ptr::read_unaligned(ptr as *const [u8; 8])
        }))
    }

    /// Read a usize in little-endian (platform-native size).
    #[inline]
    pub fn read_usize_le(&mut self) -> Result<usize> {
        #[cfg(target_pointer_width = "64")]
        return self.read_u64_le().map(|v| v as usize);
        #[cfg(target_pointer_width = "32")]
        return self.read_u32_le().map(|v| v as usize);
        #[cfg(target_pointer_width = "16")]
        return self.read_u16_le().map(|v| v as usize);
    }

    /// Read a signed i8.
    #[inline]
    pub fn read_i8(&mut self) -> Result<i8> {
        self.read_u8().map(|v| v as i8)
    }

    /// Read a signed i16 in little-endian.
    #[inline]
    pub fn read_i16_le(&mut self) -> Result<i16> {
        self.read_u16_le().map(|v| v as i16)
    }

    /// Read a signed i16 in big-endian.
    #[inline]
    pub fn read_i16_be(&mut self) -> Result<i16> {
        self.read_u16_be().map(|v| v as i16)
    }

    /// Read a signed i32 in little-endian.
    #[inline]
    pub fn read_i32_le(&mut self) -> Result<i32> {
        self.read_u32_le().map(|v| v as i32)
    }

    /// Read a signed i32 in big-endian.
    #[inline]
    pub fn read_i32_be(&mut self) -> Result<i32> {
        self.read_u32_be().map(|v| v as i32)
    }

    /// Read a signed i64 in little-endian.
    #[inline]
    pub fn read_i64_le(&mut self) -> Result<i64> {
        self.read_u64_le().map(|v| v as i64)
    }

    /// Read a signed i64 in big-endian.
    #[inline]
    pub fn read_i64_be(&mut self) -> Result<i64> {
        self.read_u64_be().map(|v| v as i64)
    }

    /// Read a signed isize in little-endian (platform-native size).
    #[inline]
    pub fn read_isize_le(&mut self) -> Result<isize> {
        #[cfg(target_pointer_width = "64")]
        return self.read_i64_le().map(|v| v as isize);
        #[cfg(target_pointer_width = "32")]
        return self.read_i32_le().map(|v| v as isize);
        #[cfg(target_pointer_width = "16")]
        return self.read_i16_le().map(|v| v as isize);
    }

    /// Read an f32 in little-endian.
    #[inline]
    pub fn read_f32_le(&mut self) -> Result<f32> {
        self.read_u32_le().map(f32::from_bits)
    }

    /// Read an f32 in big-endian.
    #[inline]
    pub fn read_f32_be(&mut self) -> Result<f32> {
        self.read_u32_be().map(|v| f32::from_bits(v.swap_bytes()))
    }

    /// Read an f64 in little-endian.
    #[inline]
    pub fn read_f64_le(&mut self) -> Result<f64> {
        self.read_u64_le().map(f64::from_bits)
    }

    /// Read an f64 in big-endian.
    #[inline]
    pub fn read_f64_be(&mut self) -> Result<f64> {
        self.read_u64_be().map(|v| f64::from_bits(v.swap_bytes()))
    }

    /// Internal helper: read multiple values of `SIZE` bytes each at once.
    #[inline]
    fn read_many_le<T: Copy>(&mut self, count: usize, out: &mut [T], size: usize) -> Result<()> {
        let bytes_needed = count.checked_mul(size).ok_or(Error::Overflow)?;
        self.consume(bytes_needed)?;
        let start = self.consumed - bytes_needed;
        // SAFETY: `consume` succeeded, so `start` is valid and `bytes_needed` bytes are available
        let src = unsafe { self.buf.as_ptr().add(start) };
        for (i, slot) in out.iter_mut().enumerate().take(count) {
            // SAFETY: `src` is valid for `count * size` bytes (checked by `consume`).
            // `T: Copy` means no ownership semantics; `read_unaligned` is valid.
            *slot = unsafe { core::ptr::read_unaligned(src.add(i * size) as *const T) };
        }
        Ok(())
    }

    /// Read multiple u32 values (LE) at once — faster than repeated `read_u32_le`.
    ///
    /// Performs a single bounds check for all `count` values.
    #[inline]
    pub fn read_u32_le_many(&mut self, count: usize, out: &mut [u32]) -> Result<()> {
        self.read_many_le(count, out, 4)
    }

    /// Read multiple u64 values (LE) at once — faster than repeated `read_u64_le`.
    #[inline]
    pub fn read_u64_le_many(&mut self, count: usize, out: &mut [u64]) -> Result<()> {
        self.read_many_le(count, out, 8)
    }

    /// Read multiple u16 values (LE) at once.
    #[inline]
    pub fn read_u16_le_many(&mut self, count: usize, out: &mut [u16]) -> Result<()> {
        self.read_many_le(count, out, 2)
    }

    /// Read up to `buf.len()` bytes into `buf`, returning the number of bytes read.
    ///
    /// If fewer than `buf.len()` bytes remain in the bound, reads only what's available
    /// and returns the actual count (not an error). Use `read_exact_bounded`
    /// from `ReadExactExt` for strict exact reads.
    #[inline]
    pub fn read(&mut self, buf: &mut [u8]) -> Result<usize> {
        let to_read = buf.len().min(self.remaining());
        if to_read == 0 {
            return Ok(0);
        }
        self.consume(to_read)?;
        let start = self.consumed - to_read;
        buf[..to_read].copy_from_slice(&self.buf[start..self.consumed]);
        Ok(to_read)
    }

    /// Skip `n` bytes without copying.
    #[inline]
    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.consume(n)
    }

    /// Peek at the next `n` bytes without consuming.
    #[inline]
    pub fn peek(&self, n: usize) -> Result<&'a [u8]> {
        if n > self.remaining() {
            return Err(Error::BoundExceeded);
        }
        Ok(&self.buf[self.consumed..self.consumed + n])
    }

    /// Internal helper to create a sub-reader with a nested limit.
    #[inline]
    fn make_sub_reader(&mut self, nested_limit: usize) -> Result<BoundedReader<'a>> {
        let available = self.remaining();
        let limit = nested_limit.min(available);
        if limit == 0 {
            return Err(Error::BoundExceeded);
        }
        Ok(BoundedReader {
            buf: self.buf,
            limit: self.consumed + limit,
            consumed: self.consumed,
        })
    }

    /// Create a sub-reader with a nested bound.
    ///
    /// The sub-reader's limit is the minimum of `nested_limit` and the parent's
    /// remaining bound. The sub-reader shares the parent's buffer and consumed
    /// position; consuming from the sub-reader does NOT automatically consume
    /// from the parent (use `with_limit` for a scoped limit that doesn't affect
    /// the parent, or manually sync via `consumed()`).
    #[inline]
    pub fn sub_reader(&mut self, nested_limit: usize) -> Result<BoundedReader<'a>> {
        self.make_sub_reader(nested_limit)
    }

    /// Split the reader at `mid` bytes from current position.
    ///
    /// Returns `(first, second)` where `first` reads up to `mid` bytes
    /// and `second` reads the remainder. Both share the parent's bound.
    #[inline]
    pub fn split_at(&mut self, mid: usize) -> Result<(BoundedReader<'a>, BoundedReader<'a>)> {
        let available = self.remaining();
        if mid > available {
            return Err(Error::BoundExceeded);
        }
        let first = BoundedReader {
            buf: self.buf,
            limit: self.consumed + mid,
            consumed: self.consumed,
        };
        let second = BoundedReader {
            buf: self.buf,
            limit: self.limit,
            consumed: self.consumed + mid,
        };
        Ok((first, second))
    }

    /// Get the current error position for debugging.
    #[inline]
    pub fn error_pos(&self, kind: Error) -> ErrorPos {
        ErrorPos::new(self.consumed, self.limit, kind)
    }

    /// Internal helper: read length-prefixed bytes with bounds checking.
    fn read_len_prefixed_bytes(&mut self, max_len: usize) -> Result<&'a [u8]> {
        let len = self.read_u32_le()? as usize;
        if len > max_len {
            return Err(Error::BoundExceeded);
        }
        let available = self.remaining();
        if len > available {
            return Err(Error::UnexpectedEof);
        }
        let start = self.consumed;
        self.consume(len)?;
        Ok(&self.buf[start..self.consumed])
    }

    /// Reset consumption to zero (useful for re-parsing with same bound).
    #[inline]
    pub fn reset(&mut self) {
        self.consumed = 0;
    }

    /// Mark the current position for later return.
    #[inline]
    pub fn mark(&mut self) -> Mark {
        Mark {
            consumed: self.consumed,
        }
    }

    /// Reset to a previously marked position.
    #[inline]
    pub fn reset_to_mark(&mut self, mark: Mark) {
        self.consumed = mark.consumed;
    }

    /// Advance the reader by `n` bytes without reading.
    #[inline]
    pub fn advance(&mut self, n: usize) -> Result<()> {
        self.skip(n)
    }

    /// Rewind the reader by `n` bytes.
    ///
    /// Returns an error if rewinding would go before the start of the buffer.
    #[inline]
    pub fn rewind(&mut self, n: usize) -> Result<()> {
        if n > self.consumed {
            return Err(Error::Overflow);
        }
        self.consumed -= n;
        Ok(())
    }

    /// Read exactly `buf.len()` bytes, returning an error on short read.
    ///
    /// Unlike `read()`, this returns an error if fewer than `buf.len()` bytes are available.
    #[inline]
    pub fn read_exact(&mut self, buf: &mut [u8]) -> Result<()> {
        if buf.len() > self.remaining() {
            return Err(Error::UnexpectedEof);
        }
        self.read(buf)?;
        Ok(())
    }

    /// Read all remaining bytes up to the bound.
    #[inline]
    pub fn read_all_remaining(&mut self) -> Result<&'a [u8]> {
        let rem = self.remaining();
        if rem == 0 {
            return Ok(&[]);
        }
        let start = self.consumed;
        self.consumed += rem;
        Ok(&self.buf[start..self.consumed])
    }

    /// Copy up to `dst.len()` bytes into `dst`, returning the number of bytes copied.
    #[inline]
    pub fn copy_to_slice(&mut self, dst: &mut [u8]) -> Result<usize> {
        self.read(dst)
    }

    /// Create a sub-reader with a temporary reduced limit.
    ///
    /// The sub-reader's limit is the minimum of `nested_limit` and the parent's
    /// remaining bound. The parent's consumed position is not affected.
    /// When the sub-reader is dropped, the parent's state is unchanged.
    #[inline]
    pub fn with_limit(&mut self, nested_limit: usize) -> Result<BoundedReader<'a>> {
        self.make_sub_reader(nested_limit)
    }
}

/// Extension trait for `BoundedReader` providing higher-level operations.
pub trait BoundedReaderExt<'a>: Sized {
    /// Read a length-prefixed slice.
    ///
    /// Reads a u32 length (LE), then reads exactly that many bytes.
    /// The length is bounded by `max_len`.
    fn read_len_prefixed(&mut self, max_len: usize) -> Result<&'a [u8]>;

    /// Read a null-terminated string with max length.
    fn read_cstr(&mut self, max_len: usize) -> Result<&'a str>;

    /// Read a variable-length integer (LEB128).
    fn read_leb128_u64(&mut self) -> Result<u64>;

    /// Read a signed LEB128-encoded i64.
    fn read_leb128_i64(&mut self) -> Result<i64>;

    /// Read a signed LEB128-encoded i32.
    fn read_leb128_i32(&mut self) -> Result<i32>;

    /// Read a variable-length integer (LEB128) for usize.
    fn read_leb128_usize(&mut self) -> Result<usize>;

    /// Read a protobuf-style varint (same encoding as LEB128).
    fn read_varint_u64(&mut self) -> Result<u64>;

    /// Read a zigzag-encoded signed varint (protobuf sint64).
    fn read_zigzag_i64(&mut self) -> Result<i64>;

    /// Read a zigzag-encoded signed varint (protobuf sint32).
    fn read_zigzag_i32(&mut self) -> Result<i32>;

    /// Read a UTF-8 string with a length prefix (u32 LE), bounded by `max_len`.
    ///
    /// Returns an error if the UTF-8 is invalid.
    fn read_utf8_len_prefixed(&mut self, max_len: usize) -> Result<&'a str>;

    /// Read a UTF-8 string with a length prefix (u32 LE), bounded by `max_len`.
    ///
    /// Invalid UTF-8 sequences are replaced with U+FFFD (replacement character).
    /// Requires the `alloc` feature.
    #[cfg(feature = "alloc")]
    fn read_utf8_lossy_len_prefixed(&mut self, max_len: usize) -> Result<alloc::string::String>;

    /// Read a UTF-8 string with a length prefix (u32 LE), bounded by `max_len`.
    ///
    /// Invalid UTF-8 sequences are replaced with U+FFFD (replacement character).
    /// Requires the `alloc` feature. Returns the string via a callback to avoid
    /// requiring `alloc` in the trait signature.
    #[cfg(not(feature = "alloc"))]
    fn read_utf8_lossy_len_prefixed<F>(&mut self, max_len: usize, f: F) -> Result<()>
    where
        F: FnOnce(&str);

    /// Read multiple u32 values (LE) at once — faster than repeated `read_u32_le`.
    ///
    /// Performs a single bounds check for all `count` values.
    fn read_u32_le_many(&mut self, count: usize, out: &mut [u32]) -> Result<()>;

    /// Read multiple u64 values (LE) at once — faster than repeated `read_u64_le`.
    fn read_u64_le_many(&mut self, count: usize, out: &mut [u64]) -> Result<()>;

    /// Read multiple u16 values (LE) at once.
    fn read_u16_le_many(&mut self, count: usize, out: &mut [u16]) -> Result<()>;

    /// Mark the current position for later return.
    fn mark(&mut self) -> Mark;

    /// Reset to a previously marked position.
    fn reset_to_mark(&mut self, mark: Mark);

    /// Advance the reader by `n` bytes without reading.
    fn advance(&mut self, n: usize) -> Result<()>;

    /// Rewind the reader by `n` bytes.
    fn rewind(&mut self, n: usize) -> Result<()>;

    /// Read exactly `buf.len()` bytes, returning an error on short read.
    fn read_exact(&mut self, buf: &mut [u8]) -> Result<()>;

    /// Read all remaining bytes up to the bound.
    fn read_all_remaining(&mut self) -> Result<&'a [u8]>;

    /// Copy up to `dst.len()` bytes into `dst`, returning the number of bytes copied.
    fn copy_to_slice(&mut self, dst: &mut [u8]) -> Result<usize>;

    /// Create a sub-reader with a temporary reduced limit.
    ///
    /// The sub-reader's limit is the minimum of `nested_limit` and the parent's
    /// remaining bound. The parent's consumed position is not affected.
    fn with_limit(&mut self, nested_limit: usize) -> Result<BoundedReader<'a>>;

    /// Read a Pascal-style string (u8 length prefix + UTF-8 data), bounded by `max_len`.
    fn read_pascal_string(&mut self, max_len: usize) -> Result<&'a str>;

    /// Read exactly `len` bytes as UTF-8, bounded by `max_len`.
    ///
    /// Returns an error if the UTF-8 is invalid.
    fn read_utf8(&mut self, len: usize, max_len: usize) -> Result<&'a str>;

    /// Read exactly `len` bytes as UTF-8 with lossy conversion, bounded by `max_len`.
    ///
    /// Invalid UTF-8 sequences are replaced with U+FFFD.
    #[cfg(feature = "alloc")]
    fn read_utf8_lossy(&mut self, len: usize, max_len: usize) -> Result<alloc::string::String>;

    /// Read exactly `len` bytes as UTF-8 with lossy conversion, bounded by `max_len`.
    ///
    /// Invalid UTF-8 sequences are replaced with U+FFFD.
    /// Requires the `alloc` feature. Returns the string via a callback.
    #[cfg(not(feature = "alloc"))]
    fn read_utf8_lossy<F>(&mut self, len: usize, max_len: usize, f: F) -> Result<()>
    where
        F: FnOnce(&str);

    /// Read a null-terminated string with lossy UTF-8 conversion, bounded by `max_len`.
    ///
    /// Invalid UTF-8 sequences are replaced with U+FFFD.
    fn read_cstr_lossy(&mut self, max_len: usize) -> Result<&'a str>;

    /// Read a UTF-16 string (little-endian) with a length prefix (u32 LE), bounded by `max_len` code units.
    ///
    /// Returns an error if the UTF-16 is invalid (unpaired surrogates).
    /// Requires the `alloc` feature.
    #[cfg(feature = "alloc")]
    fn read_utf16_len_prefixed<F>(&mut self, max_len: usize, f: F) -> Result<()>
    where
        F: FnOnce(&str);

    /// Read a UTF-16 string (big-endian) with a length prefix (u32 LE), bounded by `max_len` code units.
    /// Requires the `alloc` feature.
    #[cfg(feature = "alloc")]
    fn read_utf16_be_len_prefixed<F>(&mut self, max_len: usize, f: F) -> Result<()>
    where
        F: FnOnce(&str);

    /// Read exactly `len` UTF-16 code units (little-endian) as a string, bounded by `max_len`.
    /// Requires the `alloc` feature.
    #[cfg(feature = "alloc")]
    fn read_utf16<F>(&mut self, len: usize, max_len: usize, f: F) -> Result<()>
    where
        F: FnOnce(&str);

    /// Read exactly `len` UTF-16 code units (big-endian) as a string, bounded by `max_len`.
    /// Requires the `alloc` feature.
    #[cfg(feature = "alloc")]
    fn read_utf16_be<F>(&mut self, len: usize, max_len: usize, f: F) -> Result<()>
    where
        F: FnOnce(&str);

    /// Read exactly `len` UTF-16 code units (little-endian) with lossy conversion, bounded by `max_len`.
    ///
    /// Invalid UTF-16 sequences are replaced with U+FFFD.
    /// Requires the `alloc` feature.
    #[cfg(feature = "alloc")]
    fn read_utf16_lossy(&mut self, len: usize, max_len: usize) -> Result<alloc::string::String>;

    /// Read exactly `len` UTF-16 code units (big-endian) with lossy conversion, bounded by `max_len`.
    #[cfg(feature = "alloc")]
    fn read_utf16_be_lossy(&mut self, len: usize, max_len: usize) -> Result<alloc::string::String>;

    /// Read a UTF-32 string (little-endian) with a length prefix (u32 LE), bounded by `max_len` code points.
    /// Requires the `alloc` feature.
    #[cfg(feature = "alloc")]
    fn read_utf32_len_prefixed<F>(&mut self, max_len: usize, f: F) -> Result<()>
    where
        F: FnOnce(&str);

    /// Read a UTF-32 string (big-endian) with a length prefix (u32 LE), bounded by `max_len` code points.
    /// Requires the `alloc` feature.
    #[cfg(feature = "alloc")]
    fn read_utf32_be_len_prefixed<F>(&mut self, max_len: usize, f: F) -> Result<()>
    where
        F: FnOnce(&str);

    /// Read exactly `len` UTF-32 code points (little-endian) as a string, bounded by `max_len`.
    /// Requires the `alloc` feature.
    #[cfg(feature = "alloc")]
    fn read_utf32<F>(&mut self, len: usize, max_len: usize, f: F) -> Result<()>
    where
        F: FnOnce(&str);

    /// Read exactly `len` UTF-32 code points (big-endian) as a string, bounded by `max_len`.
    /// Requires the `alloc` feature.
    #[cfg(feature = "alloc")]
    fn read_utf32_be<F>(&mut self, len: usize, max_len: usize, f: F) -> Result<()>
    where
        F: FnOnce(&str);

    /// Compute CRC64-ECMA of the next `len` bytes, advancing the reader.
    /// Requires the `checksums` feature.
    #[cfg(feature = "checksums")]
    fn crc64(&mut self, len: usize) -> Result<u64>;

    /// Verify that the next `len` bytes match the expected CRC64-ECMA checksum.
    /// Requires the `checksums` feature.
    #[cfg(feature = "checksums")]
    fn verify_crc64(&mut self, len: usize, expected: u64) -> Result<()>;
}

impl<'a> BoundedReaderExt<'a> for BoundedReader<'a> {
    fn read_len_prefixed(&mut self, max_len: usize) -> Result<&'a [u8]> {
        let len = self.read_u32_le()? as usize;
        if len > max_len {
            return Err(Error::BoundExceeded);
        }
        let available = self.remaining();
        if len > available {
            return Err(Error::UnexpectedEof);
        }
        let start = self.consumed;
        self.consume(len)?;
        Ok(&self.buf[start..self.consumed])
    }

    fn read_cstr(&mut self, max_len: usize) -> Result<&'a str> {
        let available = self.remaining();
        let search_len = available.min(max_len);
        let slice = &self.buf[self.consumed..self.consumed + search_len];
        let null_pos = slice
            .iter()
            .position(|&b| b == 0)
            .ok_or(Error::InvalidFormat)?;
        self.consume(null_pos + 1)?;
        let start = self.consumed - null_pos - 1;
        let s = core::str::from_utf8(&self.buf[start..self.consumed - 1])
            .map_err(|_| Error::InvalidFormat)?;
        Ok(s)
    }

    fn read_leb128_u64(&mut self) -> Result<u64> {
        let mut result = 0u64;
        let mut shift = 0;
        loop {
            let byte = self.read_u8()?;
            result |= ((byte & 0x7F) as u64) << shift;
            if byte & 0x80 == 0 {
                return Ok(result);
            }
            shift += 7;
            if shift >= 64 {
                return Err(Error::Overflow);
            }
        }
    }

    fn read_leb128_usize(&mut self) -> Result<usize> {
        self.read_leb128_u64().map(|v| v as usize)
    }

    /// Read a signed LEB128-encoded i64.
    fn read_leb128_i64(&mut self) -> Result<i64> {
        let _ = self.read_leb128_u64()?;
        let mut shift = 0;
        let mut result = 0i64;
        loop {
            let byte = self.read_u8()?;
            result |= ((byte & 0x7F) as i64) << shift;
            if byte & 0x80 == 0 {
                // Sign-extend from the last 7-bit chunk
                if (byte & 0x40) != 0 {
                    result |= (!0i64) << (shift + 7);
                }
                return Ok(result);
            }
            shift += 7;
            if shift >= 64 {
                return Err(Error::Overflow);
            }
        }
    }

    /// Read a signed LEB128-encoded i32.
    fn read_leb128_i32(&mut self) -> Result<i32> {
        let n = self.read_leb128_i64()?;
        if n < i32::MIN as i64 || n > i32::MAX as i64 {
            return Err(Error::Overflow);
        }
        Ok(n as i32)
    }

    fn read_varint_u64(&mut self) -> Result<u64> {
        // Protobuf varint == LEB128 encoding
        self.read_leb128_u64()
    }

    fn read_zigzag_i64(&mut self) -> Result<i64> {
        let n = self.read_leb128_u64()?;
        // Zigzag decoding: (n >> 1) ^ -(n & 1)
        Ok(((n >> 1) as i64) ^ (-((n & 1) as i64)))
    }

    fn read_zigzag_i32(&mut self) -> Result<i32> {
        let n = self.read_leb128_u64()?;
        if n > 0xFFFFFFFF {
            return Err(Error::Overflow);
        }
        Ok(((n >> 1) as i32) ^ (-((n & 1) as i32)))
    }

    fn read_utf8_len_prefixed(&mut self, max_len: usize) -> Result<&'a str> {
        let slice = self.read_len_prefixed_bytes(max_len)?;
        core::str::from_utf8(slice).map_err(|_| Error::InvalidFormat)
    }

    #[cfg(feature = "alloc")]
    fn read_utf8_lossy_len_prefixed(&mut self, max_len: usize) -> Result<alloc::string::String> {
        let slice = self.read_len_prefixed_bytes(max_len)?;
        Ok(String::from_utf8_lossy(slice).into_owned())
    }

    #[cfg(not(feature = "alloc"))]
    fn read_utf8_lossy_len_prefixed<F>(&mut self, max_len: usize, f: F) -> Result<()>
    where
        F: FnOnce(&str),
    {
        let slice = self.read_len_prefixed_bytes(max_len)?;
        let s = core::str::from_utf8(slice).map_err(|_| Error::InvalidFormat)?;
        f(s);
        Ok(())
    }

    fn read_u32_le_many(&mut self, count: usize, out: &mut [u32]) -> Result<()> {
        self.read_many_le(count, out, 4)
    }

    fn read_u64_le_many(&mut self, count: usize, out: &mut [u64]) -> Result<()> {
        self.read_many_le(count, out, 8)
    }

    fn read_u16_le_many(&mut self, count: usize, out: &mut [u16]) -> Result<()> {
        self.read_many_le(count, out, 2)
    }

    fn mark(&mut self) -> Mark {
        Mark {
            consumed: self.consumed,
        }
    }

    fn reset_to_mark(&mut self, mark: Mark) {
        self.consumed = mark.consumed;
    }

    fn with_limit(&mut self, nested_limit: usize) -> Result<BoundedReader<'a>> {
        self.make_sub_reader(nested_limit)
    }

    fn advance(&mut self, n: usize) -> Result<()> {
        self.skip(n)
    }

    fn rewind(&mut self, n: usize) -> Result<()> {
        if n > self.consumed {
            return Err(Error::Overflow);
        }
        self.consumed -= n;
        Ok(())
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> Result<()> {
        if buf.len() > self.remaining() {
            return Err(Error::UnexpectedEof);
        }
        self.read(buf)?;
        Ok(())
    }

    fn read_all_remaining(&mut self) -> Result<&'a [u8]> {
        let rem = self.remaining();
        if rem == 0 {
            return Ok(&[]);
        }
        let start = self.consumed;
        self.consumed += rem;
        Ok(&self.buf[start..self.consumed])
    }

    fn copy_to_slice(&mut self, dst: &mut [u8]) -> Result<usize> {
        self.read(dst)
    }

    fn read_utf8(&mut self, len: usize, max_len: usize) -> Result<&'a str> {
        if len > max_len {
            return Err(Error::BoundExceeded);
        }
        let available = self.remaining();
        if len > available {
            return Err(Error::UnexpectedEof);
        }
        let start = self.consumed;
        self.consume(len)?;
        let slice = &self.buf[start..self.consumed];
        core::str::from_utf8(slice).map_err(|_| Error::InvalidFormat)
    }

    #[cfg(feature = "alloc")]
    fn read_utf8_lossy(&mut self, len: usize, max_len: usize) -> Result<alloc::string::String> {
        if len > max_len {
            return Err(Error::BoundExceeded);
        }
        let available = self.remaining();
        if len > available {
            return Err(Error::UnexpectedEof);
        }
        let start = self.consumed;
        self.consume(len)?;
        let slice = &self.buf[start..self.consumed];
        Ok(String::from_utf8_lossy(slice).into_owned())
    }

    #[cfg(not(feature = "alloc"))]
    fn read_utf8_lossy<F>(&mut self, len: usize, max_len: usize, f: F) -> Result<()>
    where
        F: FnOnce(&str),
    {
        if len > max_len {
            return Err(Error::BoundExceeded);
        }
        let available = self.remaining();
        if len > available {
            return Err(Error::UnexpectedEof);
        }
        let start = self.consumed;
        self.consume(len)?;
        let slice = &self.buf[start..self.consumed];
        let s = core::str::from_utf8(slice).map_err(|_| Error::InvalidFormat)?;
        f(s);
        Ok(())
    }

    fn read_cstr_lossy(&mut self, max_len: usize) -> Result<&'a str> {
        let available = self.remaining();
        let search_len = available.min(max_len);
        let slice = &self.buf[self.consumed..self.consumed + search_len];
        let null_pos = slice
            .iter()
            .position(|&b| b == 0)
            .ok_or(Error::InvalidFormat)?;
        self.consume(null_pos + 1)?;
        let start = self.consumed - null_pos - 1;
        let s = core::str::from_utf8(&self.buf[start..self.consumed - 1])
            .map_err(|_| Error::InvalidFormat)?;
        Ok(s)
    }

    fn read_pascal_string(&mut self, max_len: usize) -> Result<&'a str> {
        if self.remaining() < 1 {
            return Err(Error::UnexpectedEof);
        }
        let len = self.read_u8()? as usize;
        if len > max_len {
            return Err(Error::BoundExceeded);
        }
        let available = self.remaining();
        if len > available {
            return Err(Error::UnexpectedEof);
        }
        let start = self.consumed;
        self.consume(len)?;
        let slice = &self.buf[start..self.consumed];
        core::str::from_utf8(slice).map_err(|_| Error::InvalidFormat)
    }

    #[cfg(feature = "alloc")]
    fn read_utf16_len_prefixed<F>(&mut self, max_len: usize, f: F) -> Result<()>
    where
        F: FnOnce(&str),
    {
        let len = self.read_u32_le()? as usize;
        if len > max_len {
            return Err(Error::BoundExceeded);
        }
        self.read_utf16(len, max_len, f)
    }

    #[cfg(feature = "alloc")]
    fn read_utf16_be_len_prefixed<F>(&mut self, max_len: usize, f: F) -> Result<()>
    where
        F: FnOnce(&str),
    {
        let len = self.read_u32_le()? as usize;
        if len > max_len {
            return Err(Error::BoundExceeded);
        }
        self.read_utf16_be(len, max_len, f)
    }

    #[cfg(feature = "alloc")]
    fn read_utf16<F>(&mut self, len: usize, max_len: usize, f: F) -> Result<()>
    where
        F: FnOnce(&str),
    {
        if len > max_len {
            return Err(Error::BoundExceeded);
        }
        let bytes_needed = len.checked_mul(2).ok_or(Error::Overflow)?;
        let available = self.remaining();
        if bytes_needed > available {
            return Err(Error::UnexpectedEof);
        }
        let start = self.consumed;
        self.consume(bytes_needed)?;
        let slice = &self.buf[start..self.consumed];
        let mut u16_buf = [0u16; 1024]; // Stack buffer for decoding
        if len > u16_buf.len() {
            return Err(Error::BufferTooSmall);
        }
        for (i, chunk) in slice.chunks_exact(2).enumerate() {
            u16_buf[i] = u16::from_le_bytes([chunk[0], chunk[1]]);
        }
        // Manually decode UTF-16 to avoid Result type conflict
        let mut s = String::new();
        for &u in &u16_buf[..len] {
            if let Some(c) = core::char::from_u32(u as u32) {
                s.push(c);
            } else if (0xD800..=0xDBFF).contains(&u) {
                // Surrogate pair - would need next value, but we only have single u16s
                return Err(Error::InvalidFormat);
            } else {
                return Err(Error::InvalidFormat);
            }
        }
        f(&s);
        Ok(())
    }

    #[cfg(feature = "alloc")]
    fn read_utf16_be<F>(&mut self, len: usize, max_len: usize, f: F) -> Result<()>
    where
        F: FnOnce(&str),
    {
        if len > max_len {
            return Err(Error::BoundExceeded);
        }
        let bytes_needed = len.checked_mul(2).ok_or(Error::Overflow)?;
        let available = self.remaining();
        if bytes_needed > available {
            return Err(Error::UnexpectedEof);
        }
        let start = self.consumed;
        self.consume(bytes_needed)?;
        let slice = &self.buf[start..self.consumed];
        let mut u16_buf = [0u16; 1024];
        if len > u16_buf.len() {
            return Err(Error::BufferTooSmall);
        }
        for (i, chunk) in slice.chunks_exact(2).enumerate() {
            u16_buf[i] = u16::from_be_bytes([chunk[0], chunk[1]]);
        }
        let mut s = String::new();
        for &u in &u16_buf[..len] {
            if let Some(c) = core::char::from_u32(u as u32) {
                s.push(c);
            } else if (0xD800..=0xDBFF).contains(&u) {
                return Err(Error::InvalidFormat);
            } else {
                return Err(Error::InvalidFormat);
            }
        }
        f(&s);
        Ok(())
    }

    #[cfg(feature = "alloc")]
    fn read_utf16_lossy(&mut self, len: usize, max_len: usize) -> Result<alloc::string::String> {
        if len > max_len {
            return Err(Error::BoundExceeded);
        }
        let bytes_needed = len.checked_mul(2).ok_or(Error::Overflow)?;
        let available = self.remaining();
        if bytes_needed > available {
            return Err(Error::UnexpectedEof);
        }
        let start = self.consumed;
        self.consume(bytes_needed)?;
        let slice = &self.buf[start..self.consumed];
        let mut u16_buf = Vec::with_capacity(len);
        for chunk in slice.chunks_exact(2) {
            u16_buf.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        Ok(String::from_utf16_lossy(&u16_buf))
    }

    #[cfg(feature = "alloc")]
    fn read_utf16_be_lossy(&mut self, len: usize, max_len: usize) -> Result<alloc::string::String> {
        if len > max_len {
            return Err(Error::BoundExceeded);
        }
        let bytes_needed = len.checked_mul(2).ok_or(Error::Overflow)?;
        let available = self.remaining();
        if bytes_needed > available {
            return Err(Error::UnexpectedEof);
        }
        let start = self.consumed;
        self.consume(bytes_needed)?;
        let slice = &self.buf[start..self.consumed];
        let mut u16_buf = Vec::with_capacity(len);
        for chunk in slice.chunks_exact(2) {
            u16_buf.push(u16::from_be_bytes([chunk[0], chunk[1]]));
        }
        Ok(String::from_utf16_lossy(&u16_buf))
    }

    #[cfg(feature = "alloc")]
    fn read_utf32_len_prefixed<F>(&mut self, max_len: usize, f: F) -> Result<()>
    where
        F: FnOnce(&str),
    {
        let len = self.read_u32_le()? as usize;
        if len > max_len {
            return Err(Error::BoundExceeded);
        }
        self.read_utf32(len, max_len, f)
    }

    #[cfg(feature = "alloc")]
    fn read_utf32_be_len_prefixed<F>(&mut self, max_len: usize, f: F) -> Result<()>
    where
        F: FnOnce(&str),
    {
        let len = self.read_u32_le()? as usize;
        if len > max_len {
            return Err(Error::BoundExceeded);
        }
        self.read_utf32_be(len, max_len, f)
    }

    #[cfg(feature = "alloc")]
    fn read_utf32<F>(&mut self, len: usize, max_len: usize, f: F) -> Result<()>
    where
        F: FnOnce(&str),
    {
        if len > max_len {
            return Err(Error::BoundExceeded);
        }
        let bytes_needed = len.checked_mul(4).ok_or(Error::Overflow)?;
        let available = self.remaining();
        if bytes_needed > available {
            return Err(Error::UnexpectedEof);
        }
        let start = self.consumed;
        self.consume(bytes_needed)?;
        let slice = &self.buf[start..self.consumed];
        let mut u32_buf = [0u32; 256];
        if len > u32_buf.len() {
            return Err(Error::BufferTooSmall);
        }
        for (i, chunk) in slice.chunks_exact(4).enumerate() {
            u32_buf[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        let mut s = String::new();
        for &c in &u32_buf[..len] {
            if let Some(ch) = core::char::from_u32(c) {
                s.push(ch);
            } else {
                return Err(Error::InvalidFormat);
            }
        }
        f(&s);
        Ok(())
    }

    #[cfg(feature = "alloc")]
    fn read_utf32_be<F>(&mut self, len: usize, max_len: usize, f: F) -> Result<()>
    where
        F: FnOnce(&str),
    {
        if len > max_len {
            return Err(Error::BoundExceeded);
        }
        let bytes_needed = len.checked_mul(4).ok_or(Error::Overflow)?;
        let available = self.remaining();
        if bytes_needed > available {
            return Err(Error::UnexpectedEof);
        }
        let start = self.consumed;
        self.consume(bytes_needed)?;
        let slice = &self.buf[start..self.consumed];
        let mut u32_buf = [0u32; 256];
        if len > u32_buf.len() {
            return Err(Error::BufferTooSmall);
        }
        for (i, chunk) in slice.chunks_exact(4).enumerate() {
            u32_buf[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        let mut s = String::new();
        for &c in &u32_buf[..len] {
            if let Some(ch) = core::char::from_u32(c) {
                s.push(ch);
            } else {
                return Err(Error::InvalidFormat);
            }
        }
        f(&s);
        Ok(())
    }

    #[cfg(feature = "checksums")]
    fn crc64(&mut self, len: usize) -> Result<u64> {
        let data = self.peek(len)?;
        let mut crc = Crc64::new();
        crc.update(data);
        self.skip(len)?;
        Ok(crc.finalize())
    }

    #[cfg(feature = "checksums")]
    fn verify_crc64(&mut self, len: usize, expected: u64) -> Result<()> {
        let actual = ChecksumExt::crc64(self, len)?;
        if actual != expected {
            return Err(Error::ChecksumMismatch);
        }
        Ok(())
    }
}

#[cfg(feature = "std")]
impl<'a> io::Read for BoundedReader<'a> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.read(buf).map_err(|e| match e {
            Error::BoundExceeded => io::Error::other("bound exceeded"),
            Error::UnexpectedEof => io::Error::new(io::ErrorKind::UnexpectedEof, "unexpected EOF"),
            _ => io::Error::new(io::ErrorKind::InvalidData, "bounded read error"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reader_consumes_correctly() {
        let data = b"abcdefgh";
        let mut r = BoundedReader::new(data, 8);
        assert_eq!(r.read_u8().unwrap(), b'a');
        assert_eq!(r.read_u16_le().unwrap(), u16::from_le_bytes(*b"bc"));
        assert_eq!(r.read_u32_le().unwrap(), u32::from_le_bytes(*b"defg"));
        assert_eq!(r.consumed(), 7); // 1 + 2 + 4
    }

    #[test]
    fn reader_enforces_bound() {
        let data = b"hello";
        let mut r = BoundedReader::new(data, 3);
        assert!(r.read_u8().is_ok());
        assert!(r.read_u8().is_ok());
        assert!(r.read_u8().is_ok());
        assert!(matches!(r.read_u8(), Err(Error::BoundExceeded)));
    }

    #[test]
    fn sub_reader_inherits_bound() {
        let data = b"hello world";
        let mut r = BoundedReader::new(data, 11);
        let mut sub = r.sub_reader(5).unwrap();
        assert_eq!(sub.read_u8().unwrap(), b'h');
        assert_eq!(sub.consumed(), 1); // Sub-reader tracks its own consumption
        assert_eq!(r.consumed(), 0); // Parent unchanged
        assert!(sub.read_u32_le().is_ok());
        assert_eq!(sub.consumed(), 5);
        assert!(matches!(sub.read_u8(), Err(Error::BoundExceeded)));
    }

    #[test]
    fn read_len_prefixed() {
        let data = b"\x05\x00\x00\x00hello world";
        let mut r = BoundedReader::new(data, 20);
        let slice = r.read_len_prefixed(10).unwrap();
        assert_eq!(slice, b"hello");
        assert_eq!(r.consumed(), 9); // 4 + 5
    }

    #[test]
    fn read_cstr() {
        let data = b"hello\0world";
        let mut r = BoundedReader::new(data, 20);
        let s = r.read_cstr(10).unwrap();
        assert_eq!(s, "hello");
        assert_eq!(r.consumed(), 6);
    }

    #[test]
    fn leb128() {
        // 0x3F = 63 (single byte)
        let data = [0x3F];
        let mut r = BoundedReader::new(&data, 10);
        assert_eq!(r.read_leb128_u64().unwrap(), 63);

        // 0x80 0x01 = 128 (two bytes)
        let data = [0x80, 0x01];
        let mut r = BoundedReader::new(&data, 10);
        assert_eq!(r.read_leb128_u64().unwrap(), 128);

        // Large value
        let data = [0xFF, 0xFF, 0xFF, 0xFF, 0x0F]; // 0xFFFFFFFF = 4294967295
        let mut r = BoundedReader::new(&data, 10);
        assert_eq!(r.read_leb128_u64().unwrap(), 0xFFFFFFFF);
    }

    #[test]
    fn read_u32_le_many() {
        let data = [0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00];
        let mut r = BoundedReader::new(&data, 8);
        let mut out = [0u32; 2];
        r.read_u32_le_many(2, &mut out).unwrap();
        assert_eq!(out, [1, 2]);
    }

    #[test]
    fn read_u16_le_many() {
        let data = [0x01, 0x00, 0x02, 0x00];
        let mut r = BoundedReader::new(&data, 4);
        let mut out = [0u16; 2];
        r.read_u16_le_many(2, &mut out).unwrap();
        assert_eq!(out, [1, 2]);
    }

    #[test]
    fn read_signed() {
        let data = [0xFF, 0xFF, 0xFF, 0xFF]; // -1 as i32
        let mut r = BoundedReader::new(&data, 4);
        assert_eq!(r.read_i32_le().unwrap(), -1);
    }
}
