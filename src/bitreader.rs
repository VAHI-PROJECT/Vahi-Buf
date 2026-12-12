//! Bit-level reader for parsing bit-packed formats.
//!
//! Useful for: TLS records, DNS compression, IPv4 headers, bitmap flags,
//! compression formats (deflate, LZ4), and any bit-packed protocol.

use crate::{BoundedReader, Error, Result};

/// A reader that operates at bit granularity with a hard bit/byte limit.
///
/// Wraps a `BoundedReader` and provides bit-level reads while maintaining
/// the same bounds enforcement.
#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    reader: BoundedReader<'a>,
    bit_buffer: u64,
    bits_in_buffer: u8,
}

impl<'a> BitReader<'a> {
    /// Create a new bit reader from a byte slice with a bit limit.
    ///
    /// `bit_limit` is the maximum number of bits that can be consumed.
    /// If `bit_limit > buf.len() * 8`, the effective limit is `buf.len() * 8`.
    #[inline]
    pub fn new(buf: &'a [u8], bit_limit: usize) -> Self {
        let byte_limit = bit_limit.div_ceil(8);
        Self {
            reader: BoundedReader::new(buf, byte_limit),
            bit_buffer: 0,
            bits_in_buffer: 0,
        }
    }

    /// Create a bit reader from an existing BoundedReader.
    #[inline]
    pub fn from_reader(reader: BoundedReader<'a>) -> Self {
        Self {
            reader,
            bit_buffer: 0,
            bits_in_buffer: 0,
        }
    }

    /// Get the underlying byte reader (consumes the BitReader).
    #[inline]
    pub fn into_reader(self) -> BoundedReader<'a> {
        self.reader
    }

    /// Get a mutable reference to the underlying byte reader.
    #[inline]
    pub fn reader_mut(&mut self) -> &mut BoundedReader<'a> {
        &mut self.reader
    }

    /// Get a reference to the underlying byte reader.
    #[inline]
    pub fn reader(&self) -> &BoundedReader<'a> {
        &self.reader
    }

    /// Remaining bits that can be read without exceeding the bound.
    #[inline]
    pub fn remaining_bits(&self) -> usize {
        self.reader.remaining() * 8 + self.bits_in_buffer as usize
    }

    /// Total bits consumed so far.
    #[inline]
    pub fn consumed_bits(&self) -> usize {
        self.reader.consumed() * 8 - self.bits_in_buffer as usize
    }

    /// Check if the bit bound has been exhausted.
    #[inline]
    pub fn is_exhausted(&self) -> bool {
        self.reader.is_exhausted() && self.bits_in_buffer == 0
    }

    /// Align to the next byte boundary (discards any buffered bits).
    #[inline]
    pub fn byte_align(&mut self) {
        self.bit_buffer = 0;
        self.bits_in_buffer = 0;
    }

    /// Read a single bit (MSB first, big-endian bit order).
    #[inline]
    pub fn read_bit(&mut self) -> Result<bool> {
        self.ensure_bits(1)?;
        let bit = (self.bit_buffer >> (self.bits_in_buffer - 1)) & 1 != 0;
        self.bits_in_buffer -= 1;
        Ok(bit)
    }

    /// Read `n` bits (1 <= n <= 64), MSB first.
    #[inline]
    pub fn read_bits(&mut self, n: u8) -> Result<u64> {
        if n == 0 {
            return Ok(0);
        }
        if n > 64 {
            return Err(Error::Overflow);
        }
        self.ensure_bits(n)?;
        let shift = self.bits_in_buffer - n;
        let result = (self.bit_buffer >> shift) & ((1u64 << n) - 1);
        self.bits_in_buffer -= n;
        Ok(result)
    }

    /// Read `n` bits as u32 (1 <= n <= 32), MSB first.
    #[inline]
    pub fn read_bits_u32(&mut self, n: u8) -> Result<u32> {
        self.read_bits(n).map(|v| v as u32)
    }

    /// Read `n` bits as u16 (1 <= n <= 16), MSB first.
    #[inline]
    pub fn read_bits_u16(&mut self, n: u8) -> Result<u16> {
        self.read_bits(n).map(|v| v as u16)
    }

    /// Read `n` bits as u8 (1 <= n <= 8), MSB first.
    #[inline]
    pub fn read_bits_u8(&mut self, n: u8) -> Result<u8> {
        self.read_bits(n).map(|v| v as u8)
    }

    /// Read bits LSB first (little-endian bit order).
    #[inline]
    pub fn read_bits_le(&mut self, n: u8) -> Result<u64> {
        if n == 0 {
            return Ok(0);
        }
        if n > 64 {
            return Err(Error::Overflow);
        }
        // Read enough bytes to cover n bits
        let bytes_needed = n.div_ceil(8);
        self.ensure_bits(bytes_needed * 8)?;
        // Extract lower n bits directly (LSB-first = just the lower bits of buffer)
        let mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let result = self.bit_buffer & mask;
        self.bits_in_buffer -= n;
        self.bit_buffer >>= n;
        Ok(result)
    }

    /// Ensure at least `n` bits are in the buffer.
    #[inline]
    fn ensure_bits(&mut self, n: u8) -> Result<()> {
        while self.bits_in_buffer < n {
            if self.reader.is_exhausted() {
                return Err(Error::UnexpectedEof);
            }
            let byte = self.reader.read_u8()?;
            self.bit_buffer = (self.bit_buffer << 8) | byte as u64;
            self.bits_in_buffer += 8;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitreader_basic() {
        // 0b10110011 = 0xB3
        let data = [0xB3];
        let mut r = BitReader::new(&data, 8);
        assert_eq!(r.read_bit().unwrap(), true); // 1
        assert_eq!(r.read_bit().unwrap(), false); // 0
        assert_eq!(r.read_bit().unwrap(), true); // 1
        assert_eq!(r.read_bit().unwrap(), true); // 1
        assert_eq!(r.read_bit().unwrap(), false); // 0
        assert_eq!(r.read_bit().unwrap(), false); // 0
        assert_eq!(r.read_bit().unwrap(), true); // 1
        assert_eq!(r.read_bit().unwrap(), true); // 1
        assert!(matches!(r.read_bit(), Err(Error::UnexpectedEof)));
    }

    #[test]
    fn bitreader_read_bits() {
        // 0b10110011 0b01010101 = 0xB3 0x55
        let data = [0xB3, 0x55];
        let mut r = BitReader::new(&data, 16);
        assert_eq!(r.read_bits(4).unwrap(), 0b1011);
        assert_eq!(r.read_bits(4).unwrap(), 0b0011);
        assert_eq!(r.read_bits(8).unwrap(), 0b01010101);
    }

    #[test]
    fn bitreader_byte_align() {
        let data = [0xFF, 0x00];
        let mut r = BitReader::new(&data, 16);
        assert_eq!(r.read_bits(3).unwrap(), 0b111);
        r.byte_align();
        assert_eq!(r.read_bits(8).unwrap(), 0x00);
    }

    #[test]
    fn bitreader_remaining() {
        let data = [0xFF, 0xFF];
        let mut r = BitReader::new(&data, 16);
        assert_eq!(r.remaining_bits(), 16);
        r.read_bits(5).unwrap();
        assert_eq!(r.remaining_bits(), 11);
        assert_eq!(r.consumed_bits(), 5);
    }

    #[test]
    fn bitreader_from_reader() {
        let data = [0xAA, 0x55];
        let reader = BoundedReader::new(&data, 2);
        let mut r = BitReader::from_reader(reader);
        assert_eq!(r.read_bits(8).unwrap(), 0xAA);
        assert_eq!(r.read_bits(8).unwrap(), 0x55);
    }
}
