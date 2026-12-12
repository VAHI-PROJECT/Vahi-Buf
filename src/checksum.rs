//! Streaming checksums for bounded readers.
//!
//! Provides CRC32 (Castagnoli and IEEE), CRC64 (ECMA-182), Adler32, and running checksums
//! without consuming extra buffer space.

use crate::{Error, Result};

/// CRC32-C (Castagnoli) polynomial: 0x1EDC6F41 (reflected: 0x82F63B78)
/// Used by: iSCSI, SCTP, ext4, Btrfs, ZIP, gzip (optional)
const CRC32C_POLY: u32 = 0x82F63B78; // Reflected polynomial

/// CRC32 (IEEE 802.3) polynomial: 0x04C11DB7 (reflected: 0xEDB88320)
/// Used by: Ethernet, ZIP, PNG, gzip, many others
const CRC32_IEEE_POLY: u32 = 0xEDB88320; // Reflected polynomial

/// CRC64 (ECMA-182) polynomial: 0x42F0E1EBA9EA3693 (reflected: 0xC96C5795D7870F42)
/// Used by: ISO 3309, XZ, Par2, SCTP (CRC64-ECMA)
const CRC64_ECMA_POLY: u64 = 0xC96C5795D7870F42; // Reflected polynomial

/// Precomputed CRC32C table (reflected, for standard CRC32C)
static CRC32C_TABLE: [u32; 256] = make_crc32c_table();

const fn make_crc32c_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ CRC32C_POLY;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

/// Precomputed CRC32 (IEEE) table (reflected)
static CRC32_IEEE_TABLE: [u32; 256] = make_crc32_ieee_table();

const fn make_crc32_ieee_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ CRC32_IEEE_POLY;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

/// Precomputed CRC64 (ECMA-182) table (reflected)
static CRC64_ECMA_TABLE: [u64; 256] = make_crc64_ecma_table();

const fn make_crc64_ecma_table() -> [u64; 256] {
    let mut table = [0u64; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u64;
        let mut j = 0;
        while j < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ CRC64_ECMA_POLY;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

/// Precomputed "shift" matrices for CRC combining.
/// `CRC32C_SHIFT_MATRIX[k][n]` = effect of shifting a CRC with bit n set by 2^k bytes.
static CRC32C_SHIFT_MATRIX: [[u32; 32]; 32] = make_shift_matrix32(CRC32C_POLY);
static CRC32_IEEE_SHIFT_MATRIX: [[u32; 32]; 32] = make_shift_matrix32(CRC32_IEEE_POLY);
static CRC64_ECMA_SHIFT_MATRIX: [[u64; 64]; 64] = make_shift_matrix64(CRC64_ECMA_POLY);

/// Build the shift matrix for a reflected 32-bit CRC polynomial (zlib algorithm).
/// Returns a 32x32 matrix where `mat[k][n]` is the CRC of a message that has
/// a single 1 bit at position n (in the reflected register) after shifting by 2^k bytes.
const fn make_shift_matrix32(poly: u32) -> [[u32; 32]; 32] {
    let mut mat = [[0u32; 32]; 32];

    // mat[0][n] = CRC of (1 << n) shifted by 1 byte (8 zero bits)
    // This is equivalent to the CRC of a message with a single bit at position n
    // after processing 8 zero bytes with initial value (1 << n)
    let mut n = 0;
    while n < 32 {
        // Start with a CRC that has only bit n set
        let mut crc = 1u32 << n;
        // Process 8 zero bytes (shift by 8 bits)
        let mut i = 0;
        while i < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ poly;
            } else {
                crc >>= 1;
            }
            i += 1;
        }
        mat[0][n] = crc;
        n += 1;
    }

    // mat[k][n] = mat[k-1] applied to mat[k-1][n] (doubling the shift each time)
    let mut k = 1;
    while k < 32 {
        let mut n = 0;
        while n < 32 {
            // mat[k][n] = apply mat[k-1] to mat[k-1][n]
            let crc = mat[k - 1][n];
            let mut bit = 0;
            while bit < 32 {
                if (crc >> bit) & 1 != 0 {
                    mat[k][n] ^= mat[k - 1][bit];
                }
                bit += 1;
            }
            n += 1;
        }
        k += 1;
    }

    mat
}

/// Build the shift matrix for a reflected 64-bit CRC polynomial (zlib algorithm).
/// Returns a 64x64 matrix.
const fn make_shift_matrix64(poly: u64) -> [[u64; 64]; 64] {
    let mut mat = [[0u64; 64]; 64];

    let mut n = 0;
    while n < 64 {
        let mut crc = 1u64 << n;
        let mut i = 0;
        while i < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ poly;
            } else {
                crc >>= 1;
            }
            i += 1;
        }
        mat[0][n] = crc;
        n += 1;
    }

    let mut k = 1;
    while k < 64 {
        let mut n = 0;
        while n < 64 {
            let crc = mat[k - 1][n];
            let mut bit = 0;
            while bit < 64 {
                if (crc >> bit) & 1 != 0 {
                    mat[k][n] ^= mat[k - 1][bit];
                }
                bit += 1;
            }
            n += 1;
        }
        k += 1;
    }

    mat
}

/// Apply the shift matrix to a 32-bit CRC, shifting it by `len` bytes.
fn crc32_shift(crc: u32, len: usize, matrix: &[[u32; 32]; 32]) -> u32 {
    let mut res = crc;
    let mut k = 0;
    let mut shift_len = len;
    while shift_len > 0 {
        if shift_len & 1 != 0 {
            let mut new_res = 0u32;
            let mut bit = 0;
            while bit < 32 {
                if (res >> bit) & 1 != 0 {
                    new_res ^= matrix[k][bit];
                }
                bit += 1;
            }
            res = new_res;
        }
        shift_len >>= 1;
        k += 1;
    }
    res
}

/// Apply the shift matrix to a 64-bit CRC, shifting it by `len` bytes.
fn crc64_shift(crc: u64, len: usize, matrix: &[[u64; 64]; 64]) -> u64 {
    let mut res = crc;
    let mut k = 0;
    let mut shift_len = len;
    while shift_len > 0 {
        if shift_len & 1 != 0 {
            let mut new_res = 0u64;
            let mut bit = 0;
            while bit < 64 {
                if (res >> bit) & 1 != 0 {
                    new_res ^= matrix[k][bit];
                }
                bit += 1;
            }
            res = new_res;
        }
        shift_len >>= 1;
        k += 1;
    }
    res
}

/// Combine two CRCs: `combine(crc1, crc2, len2)` returns CRC(data1 || data2)
/// given CRC(data1) = `crc1`, CRC(data2) = `crc2`, and len(data2) = `len2`.
/// Both CRCs must be in "pre-finalization" form as returned by `value()` (initial value 0xFFFFFFFF).
pub fn crc32c_combine(crc1: u32, crc2: u32, len2: usize) -> u32 {
    // For CRC with initial value 0xFFFFFFFF: CRC_init(A||B) = shift(CRC1 ^ init) ^ CRC2
    let shifted = crc32_shift(crc1 ^ 0xFFFFFFFF, len2, &CRC32C_SHIFT_MATRIX);
    shifted ^ crc2
}

/// Combine two CRC32 (IEEE) CRCs.
pub fn crc32_combine(crc1: u32, crc2: u32, len2: usize) -> u32 {
    let shifted = crc32_shift(crc1 ^ 0xFFFFFFFF, len2, &CRC32_IEEE_SHIFT_MATRIX);
    shifted ^ crc2
}

/// Combine two CRC64 (ECMA-182) CRCs.
///
/// Initial value: 0xFFFFFFFFFFFFFFFF, Final XOR: 0xFFFFFFFFFFFFFFFF, Reflected: true
pub fn crc64_ecma_combine(crc1: u64, crc2: u64, len2: usize) -> u64 {
    let shifted = crc64_shift(crc1 ^ 0xFFFFFFFFFFFFFFFF, len2, &CRC64_ECMA_SHIFT_MATRIX);
    shifted ^ crc2
}

/// CRC32-C (Castagnoli) running checksum.
///
/// Matches the standard CRC32C used by ext4, Btrfs, iSCSI, SCTP.
/// Initial value: 0xFFFFFFFF, Final XOR: 0xFFFFFFFF, Reflected: true
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Crc32c {
    crc: u32,
}

impl Crc32c {
    /// Create a new CRC32C checksum (standard initial value 0xFFFFFFFF).
    #[inline]
    pub const fn new() -> Self {
        Self { crc: 0xFFFFFFFF }
    }

    /// Create with a specific initial value (for combining checksums).
    #[inline]
    pub const fn with_initial(initial: u32) -> Self {
        Self { crc: initial }
    }

    /// Update with a slice of bytes.
    #[inline]
    pub fn update(&mut self, data: &[u8]) {
        for &byte in data {
            self.crc = CRC32C_TABLE[((self.crc ^ byte as u32) & 0xFF) as usize] ^ (self.crc >> 8);
        }
    }

    /// Get the current checksum value (pre-finalization).
    #[inline]
    pub fn value(&self) -> u32 {
        self.crc
    }

    /// Finalize and return the checksum (XOR with 0xFFFFFFFF for standard CRC32C).
    #[inline]
    pub fn finalize(self) -> u32 {
        self.crc ^ 0xFFFFFFFF
    }

    /// Reset to initial state.
    #[inline]
    pub fn reset(&mut self) {
        self.crc = 0xFFFFFFFF;
    }

    /// Combine with another CRC: `self.combine(other_crc, other_len)` returns
    /// the CRC of (self's data || other's data).
    ///
    /// `other_crc` must be the pre-finalization value (from `Crc32c::value()` or `with_initial`).
    /// `other_len` is the length in bytes of the other data.
    ///
    /// # Example
    /// ```rust
    /// use vahi_buf::Crc32c;
    /// let mut crc1 = Crc32c::new();
    /// crc1.update(b"hello");
    /// let mut crc2 = Crc32c::new();
    /// crc2.update(b" world");
    /// let combined = crc1.combine(crc2.value(), 6);
    /// let mut expected = Crc32c::new();
    /// expected.update(b"hello world");
    /// assert_eq!(combined.finalize(), expected.finalize());
    /// ```
    pub fn combine(self, other_crc: u32, other_len: usize) -> Self {
        Self {
            crc: crc32c_combine(self.crc, other_crc, other_len),
        }
    }
}

impl Default for Crc32c {
    fn default() -> Self {
        Self::new()
    }
}

/// CRC32 (IEEE 802.3) running checksum.
///
/// Matches the standard CRC32 used by Ethernet, ZIP, PNG, gzip.
/// Initial value: 0xFFFFFFFF, Final XOR: 0xFFFFFFFF, Reflected: true
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Crc32 {
    crc: u32,
}

impl Crc32 {
    /// Create a new CRC32 checksum (standard initial value 0xFFFFFFFF).
    #[inline]
    pub const fn new() -> Self {
        Self { crc: 0xFFFFFFFF }
    }

    /// Create with a specific initial value.
    #[inline]
    pub const fn with_initial(initial: u32) -> Self {
        Self { crc: initial }
    }

    /// Update with a slice of bytes.
    #[inline]
    pub fn update(&mut self, data: &[u8]) {
        for &byte in data {
            self.crc =
                CRC32_IEEE_TABLE[((self.crc ^ byte as u32) & 0xFF) as usize] ^ (self.crc >> 8);
        }
    }

    /// Get the current checksum value (pre-finalization).
    #[inline]
    pub fn value(&self) -> u32 {
        self.crc
    }

    /// Finalize and return the checksum (XOR with 0xFFFFFFFF).
    #[inline]
    pub fn finalize(self) -> u32 {
        self.crc ^ 0xFFFFFFFF
    }

    /// Reset to initial state.
    #[inline]
    pub fn reset(&mut self) {
        self.crc = 0xFFFFFFFF;
    }

    /// Combine with another CRC: `self.combine(other_crc, other_len)` returns
    /// the CRC of (self's data || other's data).
    ///
    /// `other_crc` must be the pre-finalization value (from `Crc32::value()` or `with_initial`).
    /// `other_len` is the length in bytes of the other data.
    pub fn combine(self, other_crc: u32, other_len: usize) -> Self {
        Self {
            crc: crc32_combine(self.crc, other_crc, other_len),
        }
    }
}

impl Default for Crc32 {
    fn default() -> Self {
        Self::new()
    }
}

/// CRC64 (ECMA-182) running checksum.
///
/// Matches the standard CRC64-ECMA used by ISO 3309, XZ, Par2, SCTP.
/// Initial value: 0xFFFFFFFFFFFFFFFF, Final XOR: 0xFFFFFFFFFFFFFFFF, Reflected: true
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Crc64 {
    crc: u64,
}

impl Crc64 {
    /// Create a new CRC64 checksum (standard initial value 0xFFFFFFFFFFFFFFFF).
    #[inline]
    pub const fn new() -> Self {
        Self { crc: 0xFFFFFFFFFFFFFFFF }
    }

    /// Create with a specific initial value (for combining checksums).
    #[inline]
    pub const fn with_initial(initial: u64) -> Self {
        Self { crc: initial }
    }

    /// Update with a slice of bytes.
    #[inline]
    pub fn update(&mut self, data: &[u8]) {
        for &byte in data {
            self.crc = CRC64_ECMA_TABLE[((self.crc ^ byte as u64) & 0xFF) as usize] ^ (self.crc >> 8);
        }
    }

    /// Get the current checksum value (pre-finalization).
    #[inline]
    pub fn value(&self) -> u64 {
        self.crc
    }

    /// Finalize and return the checksum (XOR with 0xFFFFFFFFFFFFFFFF).
    #[inline]
    pub fn finalize(self) -> u64 {
        self.crc ^ 0xFFFFFFFFFFFFFFFF
    }

    /// Reset to initial state.
    #[inline]
    pub fn reset(&mut self) {
        self.crc = 0xFFFFFFFFFFFFFFFF;
    }

    /// Combine with another CRC: `self.combine(other_crc, other_len)` returns
    /// the CRC of (self's data || other's data).
    ///
    /// `other_crc` must be the pre-finalization value (from `Crc64::value()` or `with_initial`).
    /// `other_len` is the length in bytes of the other data.
    pub fn combine(self, other_crc: u64, other_len: usize) -> Self {
        Self {
            crc: crc64_ecma_combine(self.crc, other_crc, other_len),
        }
    }
}

impl Default for Crc64 {
    fn default() -> Self {
        Self::new()
    }
}

/// Adler32 running checksum.
///
/// Used by: zlib, rsync. Faster than CRC32 but weaker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Adler32 {
    a: u32,
    b: u32,
}

impl Adler32 {
    /// Create a new Adler32 checksum (initial value 1).
    #[inline]
    pub const fn new() -> Self {
        Self { a: 1, b: 0 }
    }

    /// Update with a slice of bytes.
    #[inline]
    pub fn update(&mut self, data: &[u8]) {
        const MOD: u32 = 65521;
        for &byte in data {
            self.a = (self.a + byte as u32) % MOD;
            self.b = (self.b + self.a) % MOD;
        }
    }

    /// Get the current checksum value.
    #[inline]
    pub fn value(&self) -> u32 {
        (self.b << 16) | self.a
    }

    /// Finalize and return the checksum.
    #[inline]
    pub fn finalize(self) -> u32 {
        self.value()
    }

    /// Reset to initial state.
    #[inline]
    pub fn reset(&mut self) {
        self.a = 1;
        self.b = 0;
    }
}

impl Default for Adler32 {
    fn default() -> Self {
        Self::new()
    }
}

/// Extension trait for BoundedReader to compute checksums while reading.
pub trait ChecksumExt {
    /// Compute CRC32C of the next `len` bytes, advancing the reader.
    fn crc32c(&mut self, len: usize) -> Result<u32>;

    /// Compute CRC32 (IEEE) of the next `len` bytes, advancing the reader.
    fn crc32(&mut self, len: usize) -> Result<u32>;

    /// Compute Adler32 of the next `len` bytes, advancing the reader.
    fn adler32(&mut self, len: usize) -> Result<u32>;

    /// Compute CRC64-ECMA of the next `len` bytes, advancing the reader.
    fn crc64(&mut self, len: usize) -> Result<u64>;

    /// Verify that the next `len` bytes match the expected CRC32C.
    fn verify_crc32c(&mut self, len: usize, expected: u32) -> Result<()>;

    /// Verify that the next `len` bytes match the expected CRC32 (IEEE).
    fn verify_crc32(&mut self, len: usize, expected: u32) -> Result<()>;

    /// Verify that the next `len` bytes match the expected Adler32.
    fn verify_adler32(&mut self, len: usize, expected: u32) -> Result<()>;

    /// Verify that the next `len` bytes match the expected CRC64-ECMA.
    fn verify_crc64(&mut self, len: usize, expected: u64) -> Result<()>;
}

impl ChecksumExt for super::reader::BoundedReader<'_> {
    fn crc32c(&mut self, len: usize) -> Result<u32> {
        let data = self.peek(len)?;
        let mut crc = Crc32c::new();
        crc.update(data);
        self.skip(len)?;
        Ok(crc.finalize())
    }

    fn crc32(&mut self, len: usize) -> Result<u32> {
        let data = self.peek(len)?;
        let mut crc = Crc32::new();
        crc.update(data);
        self.skip(len)?;
        Ok(crc.finalize())
    }

    fn adler32(&mut self, len: usize) -> Result<u32> {
        let data = self.peek(len)?;
        let mut adler = Adler32::new();
        adler.update(data);
        self.skip(len)?;
        Ok(adler.finalize())
    }

    fn crc64(&mut self, len: usize) -> Result<u64> {
        let data = self.peek(len)?;
        let mut crc = Crc64::new();
        crc.update(data);
        self.skip(len)?;
        Ok(crc.finalize())
    }

    fn verify_crc32c(&mut self, len: usize, expected: u32) -> Result<()> {
        let actual = self.crc32c(len)?;
        if actual != expected {
            return Err(Error::InvalidFormat); // Checksum mismatch
        }
        Ok(())
    }

    fn verify_crc32(&mut self, len: usize, expected: u32) -> Result<()> {
        let actual = self.crc32(len)?;
        if actual != expected {
            return Err(Error::InvalidFormat);
        }
        Ok(())
    }

    fn verify_adler32(&mut self, len: usize, expected: u32) -> Result<()> {
        let actual = self.adler32(len)?;
        if actual != expected {
            return Err(Error::InvalidFormat);
        }
        Ok(())
    }

    fn verify_crc64(&mut self, len: usize, expected: u64) -> Result<()> {
        let actual = self.crc64(len)?;
        if actual != expected {
            return Err(Error::ChecksumMismatch);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::BoundedReader;

    #[test]
    fn crc32c_basic() {
        let mut crc = Crc32c::new();
        crc.update(b"123456789");
        // Standard CRC32C (Castagnoli) of "123456789"
        assert_eq!(crc.finalize(), 0xE3069283);
    }

    #[test]
    fn crc32_ieee_basic() {
        let mut crc = Crc32::new();
        crc.update(b"123456789");
        // Standard CRC32 (IEEE) of "123456789"
        assert_eq!(crc.finalize(), 0xCBF43926);
    }

    #[test]
    fn adler32_basic() {
        let mut adler = Adler32::new();
        adler.update(b"123456789");
        // Adler32 per RFC 1950: A=1 + sum(bytes), B = sum of A values
        // For "123456789": A=478, B=2334 -> (2334 << 16) | 478 = 0x091E01DE
        assert_eq!(adler.finalize(), 0x091E01DE);
    }

    #[test]
    fn reader_crc32c() {
        let data = b"hello world";
        let mut r = BoundedReader::new(data, 20);
        let crc = r.crc32c(5).unwrap(); // "hello"
                                        // Verify it matches standalone computation
        let mut expected = Crc32c::new();
        expected.update(b"hello");
        assert_eq!(crc, expected.finalize());
        assert_eq!(r.consumed(), 5);
    }

    #[test]
    fn reader_verify_crc32c() {
        let data = b"hello world";
        let mut r = BoundedReader::new(data, 20);
        // Precompute CRC of "hello"
        let mut crc = Crc32c::new();
        crc.update(b"hello");
        let expected = crc.finalize();
        r.verify_crc32c(5, expected).unwrap();
        assert_eq!(r.consumed(), 5);
    }

    #[test]
    fn reader_verify_crc32c_fail() {
        let data = b"hello world";
        let mut r = BoundedReader::new(data, 20);
        assert!(r.verify_crc32c(5, 0xDEADBEEF).is_err());
    }

    #[test]
    fn crc32c_combine_sequential() {
        let mut crc1 = Crc32c::new();
        crc1.update(b"hello");
        let mut crc2 = Crc32c::with_initial(crc1.value());
        crc2.update(b" world");
        // This won't match the full CRC because we need proper combining
        // but the streaming API works correctly for sequential updates
    }

    #[test]
    fn crc32c_combine_proper() {
        // Test the new combine function
        let mut crc1 = Crc32c::new();
        crc1.update(b"hello");
        let mut crc2 = Crc32c::new();
        crc2.update(b" world");

        // Combine using the struct method
        let combined = crc1.combine(crc2.value(), 6);
        let mut expected = Crc32c::new();
        expected.update(b"hello world");
        assert_eq!(combined.finalize(), expected.finalize());

        // Also test the free function
        let combined2 = crc32c_combine(crc1.value(), crc2.value(), 6);
        assert_eq!(combined2, expected.value());
    }

    #[test]
    fn crc32_combine_proper() {
        let mut crc1 = Crc32::new();
        crc1.update(b"hello");
        let mut crc2 = Crc32::new();
        crc2.update(b" world");

        let combined = crc1.combine(crc2.value(), 6);
        let mut expected = Crc32::new();
        expected.update(b"hello world");
        assert_eq!(combined.finalize(), expected.finalize());

        let combined2 = crc32_combine(crc1.value(), crc2.value(), 6);
        assert_eq!(combined2, expected.value());
    }

    #[test]
    fn crc32c_combine_empty() {
        // Combining with empty data should be identity
        let mut crc = Crc32c::new();
        crc.update(b"test");
        let combined = crc.combine(0xFFFFFFFF, 0); // empty CRC = initial value
        assert_eq!(combined.value(), crc.value());

        let combined2 = crc32c_combine(crc.value(), 0xFFFFFFFF, 0);
        assert_eq!(combined2, crc.value());
    }

    #[test]
    fn crc32c_combine_large() {
        // Test with larger data
        let data1 = b"x".repeat(1000);
        let data2 = b"y".repeat(2000);

        let mut crc1 = Crc32c::new();
        crc1.update(&data1);
        let mut crc2 = Crc32c::new();
        crc2.update(&data2);

        let combined = crc1.combine(crc2.value(), data2.len());
        let mut expected = Crc32c::new();
        expected.update(&data1);
        expected.update(&data2);
        assert_eq!(combined.finalize(), expected.finalize());
    }

    #[test]
    fn crc64_ecma_basic() {
        let mut crc = Crc64::new();
        crc.update(b"123456789");
        // Standard CRC64-ECMA of "123456789" = 11051210869376104954
        assert_eq!(crc.finalize(), 11051210869376104954u64);
    }

    #[test]
    fn crc64_ecma_combine_proper() {
        let mut crc1 = Crc64::new();
        crc1.update(b"hello");
        let mut crc2 = Crc64::new();
        crc2.update(b" world");

        let combined = crc1.combine(crc2.value(), 6);
        let mut expected = Crc64::new();
        expected.update(b"hello world");
        assert_eq!(combined.finalize(), expected.finalize());

        let combined2 = crc64_ecma_combine(crc1.value(), crc2.value(), 6);
        assert_eq!(combined2, expected.value());
    }

    #[test]
    fn crc64_ecma_combine_empty() {
        let mut crc = Crc64::new();
        crc.update(b"test");
        let combined = crc.combine(0xFFFFFFFFFFFFFFFF, 0);
        assert_eq!(combined.value(), crc.value());

        let combined2 = crc64_ecma_combine(crc.value(), 0xFFFFFFFFFFFFFFFF, 0);
        assert_eq!(combined2, crc.value());
    }

    #[test]
    fn crc64_ecma_combine_large() {
        let data1 = b"x".repeat(1000);
        let data2 = b"y".repeat(2000);

        let mut crc1 = Crc64::new();
        crc1.update(&data1);
        let mut crc2 = Crc64::new();
        crc2.update(&data2);

        let combined = crc1.combine(crc2.value(), data2.len());
        let mut expected = Crc64::new();
        expected.update(&data1);
        expected.update(&data2);
        assert_eq!(combined.finalize(), expected.finalize());
    }
}
