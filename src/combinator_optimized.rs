//! Heavily optimized parser combinators for vahi-buf.
//!
//! Key optimizations:
//! - Function pointers instead of capturing closures (zero allocation)
//! - SIMD-accelerated whitespace/character classification (SSE2, AVX2)
//! - Pre-computed 256-entry lookup tables for all character classification
//! - Loop unrolling and branch prediction hints
//! - Stack-allocated buffers for string parsing
//! - Fused bounds checks
//! - SIMD tag matching, number parsing, escape sequence detection
//! - Unrolled LEB128, hex, and integer parsing
//! - Branchless ASCII digit/whitespace checks

#![allow(unsafe_code)] // For SIMD and pointer arithmetic

use crate::{BoundedString, BoundedVec, Error};
#[cfg(feature = "alloc")]
use crate::{BoundedStringDyn, BoundedVecDyn};

// Local Result type for internal use (avoids conflict with crate::Result<T> = Result<T, Error>)
type OptResult<T, E = ()> = core::result::Result<T, E>;

// SIMD imports - use stable SSE2/AVX2 intrinsics
#[cfg(all(target_feature = "sse2", target_arch = "x86_64"))]
use core::arch::x86_64::*;
#[cfg(all(target_feature = "sse2", target_arch = "x86"))]
use core::arch::x86::*;

#[cfg(all(target_feature = "avx2", target_arch = "x86_64"))]
use core::arch::x86_64::__m256i;

// ============================================================================
// SIMD-accelerated character classification lookup tables (public)
// ============================================================================

/// Pre-computed lookup table for ASCII whitespace (space, tab, LF, CR, FF, VT)
pub const WHITESPACE_TABLE: [bool; 256] = {
    let mut table = [false; 256];
    table[b' ' as usize] = true;
    table[b'\t' as usize] = true;
    table[b'\n' as usize] = true;
    table[b'\r' as usize] = true;
    table[b'\x0C' as usize] = true; // FF
    table[b'\x0B' as usize] = true; // VT
    table
};

/// Pre-computed lookup table for JSON/TOML escape characters
pub const ESCAPE_TABLE: [u8; 256] = {
    let mut table = [0u8; 256];
    table[b'"' as usize] = b'"';
    table[b'\\' as usize] = b'\\';
    table[b'/' as usize] = b'/';
    table[b'b' as usize] = b'\x08';
    table[b'f' as usize] = b'\x0C';
    table[b'n' as usize] = b'\n';
    table[b'r' as usize] = b'\r';
    table[b't' as usize] = b'\t';
    table
};

/// Pre-computed lookup for hex digit values (0-15 for 0-9, A-F, a-f; 0xFF for invalid)
pub const HEX_VAL_TABLE: [u8; 256] = {
    let mut table = [0xFFu8; 256];
    let mut i = 0;
    while i <= 9 {
        table[b'0' as usize + i] = i as u8;
        i += 1;
    }
    i = 0;
    while i <= 5 {
        table[b'A' as usize + i] = 10 + i as u8;
        table[b'a' as usize + i] = 10 + i as u8;
        i += 1;
    }
    table
};

/// Pre-computed lookup for valid JSON number start characters
pub const NUMBER_START_TABLE: [bool; 256] = {
    let mut table = [false; 256];
    table[b'-' as usize] = true;
    table[b'+' as usize] = true;
    let mut i = 0;
    while i <= 9 {
        table[b'0' as usize + i] = true;
        i += 1;
    }
    table
};

/// Pre-computed lookup for valid identifier start characters (A-Z, a-z, _)
pub const IDENT_START_TABLE: [bool; 256] = {
    let mut table = [false; 256];
    let mut i = 0;
    while i <= 25 {
        table[b'A' as usize + i] = true;
        table[b'a' as usize + i] = true;
        i += 1;
    }
    table[b'_' as usize] = true;
    table
};

/// Pre-computed lookup for valid identifier continuation characters (A-Z, a-z, 0-9, _)
pub const IDENT_CONT_TABLE: [bool; 256] = {
    let mut table = IDENT_START_TABLE;
    let mut i = 0;
    while i <= 9 {
        table[b'0' as usize + i] = true;
        i += 1;
    }
    table
};

/// Pre-computed lookup for ASCII digit (0-9)
pub const ASCII_DIGIT_TABLE: [bool; 256] = {
    let mut table = [false; 256];
    let mut i = 0;
    while i <= 9 {
        table[b'0' as usize + i] = true;
        i += 1;
    }
    table
};

/// Pre-computed lookup for ASCII hex digit (0-9, A-F, a-f)
pub const ASCII_HEX_TABLE: [bool; 256] = {
    let mut table = [false; 256];
    let mut i = 0;
    while i <= 9 {
        table[b'0' as usize + i] = true;
        i += 1;
    }
    i = 0;
    while i <= 5 {
        table[b'A' as usize + i] = true;
        table[b'a' as usize + i] = true;
        i += 1;
    }
    table
};

/// Pre-computed lookup for JSON structural characters
pub const JSON_STRUCT_TABLE: [u8; 256] = {
    let mut table = [0u8; 256];
    table[b'{' as usize] = 1;
    table[b'}' as usize] = 2;
    table[b'[' as usize] = 3;
    table[b']' as usize] = 4;
    table[b':' as usize] = 5;
    table[b',' as usize] = 6;
    table
};

/// Pre-computed lookup for escape sequence detection (for SIMD fast path)
pub const ESCAPE_DETECT_TABLE: [bool; 256] = {
    let mut table = [false; 256];
    table[b'\\' as usize] = true;
    table[b'"' as usize] = true;
    table
};

/// Pre-computed lookup for newline detection
pub const NEWLINE_TABLE: [bool; 256] = {
    let mut table = [false; 256];
    table[b'\n' as usize] = true;
    table[b'\r' as usize] = true;
    table
};

// ============================================================================
// SIMD-accelerated whitespace skipping (SSE2 + AVX2)
// ============================================================================

/// SIMD-accelerated whitespace skipping (processes 16/32 bytes at a time)
#[cfg(all(target_feature = "sse2", target_arch = "x86_64"))]
#[inline(always)]
pub unsafe fn skip_whitespace_simd(buf: &[u8]) -> &[u8] {
    let mut ptr = buf.as_ptr();
    let end = buf.as_ptr().add(buf.len());
    
    // Pre-computed masks for whitespace characters
    let space_mask = _mm_set1_epi8(b' ' as i8);
    let tab_mask = _mm_set1_epi8(b'\t' as i8);
    let lf_mask = _mm_set1_epi8(b'\n' as i8);
    let cr_mask = _mm_set1_epi8(b'\r' as i8);
    let ff_mask = _mm_set1_epi8(b'\x0C' as i8);
    let vt_mask = _mm_set1_epi8(b'\x0B' as i8);
    
    #[cfg(target_feature = "avx2")]
    {
        // AVX2 path: process 32 bytes at a time
        let space_mask256 = _mm256_set1_epi8(b' ' as i8);
        let tab_mask256 = _mm256_set1_epi8(b'\t' as i8);
        let lf_mask256 = _mm256_set1_epi8(b'\n' as i8);
        let cr_mask256 = _mm256_set1_epi8(b'\r' as i8);
        let ff_mask256 = _mm256_set1_epi8(b'\x0C' as i8);
        let vt_mask256 = _mm256_set1_epi8(b'\x0B' as i8);
        
        while end as usize - ptr as usize >= 32 {
            let chunk = _mm256_loadu_si256(ptr.cast());
            let is_space = _mm256_cmpeq_epi8(chunk, space_mask256);
            let is_tab = _mm256_cmpeq_epi8(chunk, tab_mask256);
            let is_lf = _mm256_cmpeq_epi8(chunk, lf_mask256);
            let is_cr = _mm256_cmpeq_epi8(chunk, cr_mask256);
            let is_ff = _mm256_cmpeq_epi8(chunk, ff_mask256);
            let is_vt = _mm256_cmpeq_epi8(chunk, vt_mask256);
            
            let combined = _mm256_or_si256(is_space, _mm256_or_si256(is_tab, _mm256_or_si256(is_lf, _mm256_or_si256(is_cr, _mm256_or_si256(is_ff, is_vt)))));
            let mask = _mm256_movemask_epi8(combined) as u32;
            
            if mask == 0xFFFF_FFFF {
                ptr = ptr.add(32);
            } else {
                let first_non_ws = (!mask).trailing_zeros() as usize;
                ptr = ptr.add(first_non_ws);
                break;
            }
        }
    }
    
    // SSE2 path: process 16 bytes at a time
    while end as usize - ptr as usize >= 16 {
        let chunk = _mm_loadu_si128(ptr.cast());
        let is_space = _mm_cmpeq_epi8(chunk, space_mask);
        let is_tab = _mm_cmpeq_epi8(chunk, tab_mask);
        let is_lf = _mm_cmpeq_epi8(chunk, lf_mask);
        let is_cr = _mm_cmpeq_epi8(chunk, cr_mask);
        let is_ff = _mm_cmpeq_epi8(chunk, ff_mask);
        let is_vt = _mm_cmpeq_epi8(chunk, vt_mask);
        
        let combined = _mm_or_si128(is_space, _mm_or_si128(is_tab, _mm_or_si128(is_lf, _mm_or_si128(is_cr, _mm_or_si128(is_ff, is_vt)))));
        let mask = _mm_movemask_epi8(combined);
        
        if mask == 0xFFFF {
            ptr = ptr.add(16);
        } else {
            let first_non_ws = (!mask).trailing_zeros() as usize;
            ptr = ptr.add(first_non_ws);
            break;
        }
    }
    
    // Scalar tail
    while ptr < end && WHITESPACE_TABLE[unsafe { *ptr } as usize] {
        ptr = ptr.add(1);
    }
    
    core::slice::from_raw_parts(ptr, end as usize - ptr as usize)
}

#[cfg(all(target_feature = "sse2", target_arch = "x86"))]
#[inline(always)]
pub unsafe fn skip_whitespace_simd(buf: &[u8]) -> &[u8] {
    let mut ptr = buf.as_ptr();
    let end = buf.as_ptr().add(buf.len());
    
    let space_mask = _mm_set1_epi8(b' ' as i8);
    let tab_mask = _mm_set1_epi8(b'\t' as i8);
    let lf_mask = _mm_set1_epi8(b'\n' as i8);
    let cr_mask = _mm_set1_epi8(b'\r' as i8);
    let ff_mask = _mm_set1_epi8(b'\x0C' as i8);
    let vt_mask = _mm_set1_epi8(b'\x0B' as i8);
    
    while end as usize - ptr as usize >= 16 {
        let chunk = _mm_loadu_si128(ptr.cast());
        let is_space = _mm_cmpeq_epi8(chunk, space_mask);
        let is_tab = _mm_cmpeq_epi8(chunk, tab_mask);
        let is_lf = _mm_cmpeq_epi8(chunk, lf_mask);
        let is_cr = _mm_cmpeq_epi8(chunk, cr_mask);
        let is_ff = _mm_cmpeq_epi8(chunk, ff_mask);
        let is_vt = _mm_cmpeq_epi8(chunk, vt_mask);
        
        let combined = _mm_or_si128(is_space, _mm_or_si128(is_tab, _mm_or_si128(is_lf, _mm_or_si128(is_cr, _mm_or_si128(is_ff, is_vt)))));
        let mask = _mm_movemask_epi8(combined);
        
        if mask == 0xFFFF {
            ptr = ptr.add(16);
        } else {
            let first_non_ws = (!mask).trailing_zeros() as usize;
            ptr = ptr.add(first_non_ws);
            break;
        }
    }
    
    while ptr < end && WHITESPACE_TABLE[unsafe { *ptr } as usize] {
        ptr = ptr.add(1);
    }
    
    core::slice::from_raw_parts(ptr, end as usize - ptr as usize)
}

/// Branchless scalar whitespace skipping (ultra-fast for short strings)
#[inline(always)]
pub fn skip_whitespace_scalar(buf: &[u8]) -> &[u8] {
    let mut i = 0;
    let len = buf.len();
    let ptr = buf.as_ptr();
    
    // Unroll by 4 for better ILP
    while i + 4 <= len {
        let c0 = unsafe { *ptr.add(i) };
        let c1 = unsafe { *ptr.add(i + 1) };
        let c2 = unsafe { *ptr.add(i + 2) };
        let c3 = unsafe { *ptr.add(i + 3) };
        
        let w0 = WHITESPACE_TABLE[c0 as usize];
        let w1 = WHITESPACE_TABLE[c1 as usize];
        let w2 = WHITESPACE_TABLE[c2 as usize];
        let w3 = WHITESPACE_TABLE[c3 as usize];
        
        if !(w0 & w1 & w2 & w3) {
            if !w0 { return &buf[i..]; }
            if !w1 { return &buf[i + 1..]; }
            if !w2 { return &buf[i + 2..]; }
            return &buf[i + 3..];
        }
        i += 4;
    }
    
    while i < len {
        if !WHITESPACE_TABLE[unsafe { *ptr.add(i) } as usize] {
            return &buf[i..];
        }
        i += 1;
    }
    &buf[i..]
}

/// Unified whitespace skipping with automatic SIMD selection
#[inline(always)]
pub fn skip_whitespace(buf: &[u8]) -> &[u8] {
    #[cfg(target_feature = "sse2")]
    {
        if buf.len() >= 16 {
            unsafe { return skip_whitespace_simd(buf); }
        }
    }
    skip_whitespace_scalar(buf)
}

/// SIMD-accelerated comment skipping (# or //)
#[inline(always)]
pub fn skip_whitespace_and_comments(buf: &[u8]) -> &[u8] {
    let mut buf = skip_whitespace(buf);
    loop {
        if buf.len() >= 2 && buf[0] == b'/' && buf[1] == b'/' {
            buf = &buf[2..];
            // Find newline with SIMD if available
            #[cfg(target_feature = "sse2")]
            {
                if buf.len() >= 16 {
                    unsafe {
                        let mut ptr = buf.as_ptr();
                        let end = buf.as_ptr().add(buf.len());
                        let nl_mask = _mm_set1_epi8(b'\n' as i8);
                        while end as usize - ptr as usize >= 16 {
                            let chunk = _mm_loadu_si128(ptr.cast());
                            let matches = _mm_cmpeq_epi8(chunk, nl_mask);
                            let mask = _mm_movemask_epi8(matches);
                            if mask != 0 {
                                let pos = mask.trailing_zeros() as usize;
                                return skip_whitespace(&buf[pos + 1..]);
                            }
                            ptr = ptr.add(16);
                        }
                    }
                }
            }
            // Scalar fallback
            if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                buf = &buf[pos + 1..];
            } else {
                return &[];
            }
            buf = skip_whitespace(buf);
        } else if buf.len() >= 1 && buf[0] == b'#' {
            buf = &buf[1..];
            if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                buf = &buf[pos + 1..];
            } else {
                return &[];
            }
            buf = skip_whitespace(buf);
        } else {
            break;
        }
    }
    buf
}

// ============================================================================
// SIMD-accelerated fast tag matching
// ============================================================================

/// Ultra-fast tag matching for small fixed strings (1-32 bytes)
#[inline(always)]
pub fn tag_fast<'a, const N: usize>(bytes: &'a [u8; N], buf: &'a [u8]) -> Option<(&'a [u8], &'a [u8])> {
    if buf.len() < N { return None; }
    
    // For small tags (1-8 bytes), use direct comparison
    if N <= 8 {
        #[cfg(target_arch = "x86_64")]
        {
            // Use 64-bit comparison for 1-8 bytes
            let val = match N {
                1 => u64::from_le_bytes([bytes[0], 0, 0, 0, 0, 0, 0, 0]),
                2 => u64::from_le_bytes([bytes[0], bytes[1], 0, 0, 0, 0, 0, 0]),
                3 => u64::from_le_bytes([bytes[0], bytes[1], bytes[2], 0, 0, 0, 0, 0]),
                4 => u64::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3], 0, 0, 0, 0]),
                5 => u64::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], 0, 0, 0]),
                6 => u64::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], 0, 0]),
                7 => u64::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], 0]),
                8 => u64::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7]]),
                _ => unreachable!(),
            };
            let buf_val = unsafe { core::ptr::read_unaligned(buf.as_ptr() as *const u64) };
            if buf_val == val {
                return Some((&buf[..N], &buf[N..]));
            }
            return None;
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            if &buf[..N] == bytes.as_slice() {
                return Some((&buf[..N], &buf[N..]));
            }
            return None;
        }
    }
    
    // For 9-16 bytes, use SSE2 128-bit comparison
    #[cfg(all(target_feature = "sse2", target_arch = "x86_64"))]
    if N <= 16 {
        unsafe {
            let tag_vec = _mm_loadu_si128(bytes.as_ptr().cast());
            let buf_vec = _mm_loadu_si128(buf.as_ptr().cast());
            let cmp = _mm_cmpeq_epi8(tag_vec, buf_vec);
            let mask = _mm_movemask_epi8(cmp) as u32;
            if mask == (1u32 << N) - 1 {
                return Some((&buf[..N], &buf[N..]));
            }
        }
        return None;
    }
    
    // For 17-32 bytes, use AVX2 256-bit comparison
    #[cfg(all(target_feature = "avx2", target_arch = "x86_64"))]
    if N <= 32 {
        unsafe {
            let tag_vec = _mm256_loadu_si256(bytes.as_ptr().cast());
            let buf_vec = _mm256_loadu_si256(buf.as_ptr().cast());
            let cmp = _mm256_cmpeq_epi8(tag_vec, buf_vec);
            let mask = _mm256_movemask_epi8(cmp) as u32;
            if mask == (1u32 << N) - 1 {
                return Some((&buf[..N], &buf[N..]));
            }
        }
        return None;
    }
    
    // Fallback for larger tags
    if &buf[..N] == bytes.as_slice() {
        Some((&buf[..N], &buf[N..]))
    } else {
        None
    }
}

/// Generic tag function with automatic optimization
#[inline(always)]
pub fn tag_opt(bytes: &[u8]) -> impl Fn(&[u8]) -> Option<(&[u8], &[u8])> + use<'_> {
    let len = bytes.len();
    move |buf| {
        if buf.len() < len { return None; }
        if &buf[..len] == bytes {
            Some((&buf[..len], &buf[len..]))
        } else {
            None
        }
    }
}

// ============================================================================
// Optimized primitive parsers (zero-allocation, function pointers)
// ============================================================================

/// Parser function type - zero-allocation function pointer
pub type ParserFn<'a, T> = fn(&[u8]) -> Option<(T, &[u8])>;

/// Parse exact number of bytes - zero allocation
#[inline(always)]
pub fn take(n: usize) -> impl Fn(&[u8]) -> Option<(&[u8], &[u8])> {
    move |buf| {
        if buf.len() < n { return None; }
        Some((&buf[..n], &buf[n..]))
    }
}

/// Parse a specific byte - zero allocation
#[inline(always)]
pub fn tag_byte(b: u8) -> impl Fn(&[u8]) -> Option<(u8, &[u8])> {
    move |buf| {
        if buf.first().copied() == Some(b) {
            Some((b, &buf[1..]))
        } else { None }
    }
}

/// Parse a specific byte sequence - zero allocation
#[inline(always)]
pub fn tag(bytes: &'static [u8]) -> impl Fn(&[u8]) -> Option<(&[u8], &[u8])> {
    let len = bytes.len();
    move |buf| {
        if buf.len() < len { return None; }
        if &buf[..len] == bytes {
            Some((&buf[..len], &buf[len..]))
        } else { None }
    }
}

/// Parse a single byte matching predicate - zero allocation
#[inline(always)]
pub fn byte(pred: fn(u8) -> bool) -> impl Fn(&[u8]) -> Option<(u8, &[u8])> {
    move |buf| {
        let b = buf.first().copied()?;
        if pred(b) { Some((b, &buf[1..])) } else { None }
    }
}

/// Parse u8 - zero allocation
#[inline(always)]
pub fn le_u8() -> impl Fn(&[u8]) -> Option<(u8, &[u8])> {
    |buf| {
        if buf.is_empty() { return None; }
        Some((buf[0], &buf[1..]))
    }
}

/// Parse u16 LE - zero allocation
#[inline(always)]
pub fn le_u16() -> impl Fn(&[u8]) -> Option<(u16, &[u8])> {
    |buf| {
        if buf.len() < 2 { return None; }
        Some((u16::from_le_bytes([buf[0], buf[1]]), &buf[2..]))
    }
}

/// Parse u32 LE - zero allocation
#[inline(always)]
pub fn le_u32() -> impl Fn(&[u8]) -> Option<(u32, &[u8])> {
    |buf| {
        if buf.len() < 4 { return None; }
        Some((u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]), &buf[4..]))
    }
}

/// Parse u64 LE - zero allocation (unrolled)
#[inline(always)]
pub fn le_u64() -> impl Fn(&[u8]) -> Option<(u64, &[u8])> {
    |buf| {
        if buf.len() < 8 { return None; }
        let val = u64::from_le_bytes([
            buf[0], buf[1], buf[2], buf[3],
            buf[4], buf[5], buf[6], buf[7]
        ]);
        Some((val, &buf[8..]))
    }
}

/// Parse u16 BE - zero allocation
#[inline(always)]
pub fn be_u16() -> impl Fn(&[u8]) -> Option<(u16, &[u8])> {
    |buf| {
        if buf.len() < 2 { return None; }
        Some((u16::from_be_bytes([buf[0], buf[1]]), &buf[2..]))
    }
}

/// Parse u32 BE - zero allocation
#[inline(always)]
pub fn be_u32() -> impl Fn(&[u8]) -> Option<(u32, &[u8])> {
    |buf| {
        if buf.len() < 4 { return None; }
        Some((u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]), &buf[4..]))
    }
}

/// Parse u64 BE - zero allocation (unrolled)
#[inline(always)]
pub fn be_u64() -> impl Fn(&[u8]) -> Option<(u64, &[u8])> {
    |buf| {
        if buf.len() < 8 { return None; }
        let val = u64::from_be_bytes([
            buf[0], buf[1], buf[2], buf[3],
            buf[4], buf[5], buf[6], buf[7]
        ]);
        Some((val, &buf[8..]))
    }
}

/// Parse LEB128 unsigned integer - unrolled for speed
#[inline(always)]
pub fn leb128_u64() -> impl Fn(&[u8]) -> Option<(u64, &[u8])> {
    |buf| {
        let mut result = 0u64;
        let mut shift = 0;
        let len = buf.len();
        let ptr = buf.as_ptr();
        
        // Unroll first 10 iterations (max for u64)
        for i in 0..10 {
            if i >= len { return None; }
            let byte = unsafe { *ptr.add(i) };
            result |= ((byte & 0x7F) as u64) << shift;
            if byte & 0x80 == 0 {
                return Some((result, &buf[i + 1..]));
            }
            shift += 7;
        }
        None
    }
}

// ============================================================================
// Combinators (zero allocation, function pointer based)
// ============================================================================

/// Map parser output - zero allocation
#[inline(always)]
pub fn map<P, T, U>(parser: P, f: fn(T) -> U) -> impl Fn(&[u8]) -> Option<(U, &[u8])>
where
    P: Fn(&[u8]) -> Option<(T, &[u8])> + Copy,
{
    move |buf| parser(buf).map(|(t, rest)| (f(t), rest))
}

/// Sequence combinator - zero allocation
#[inline(always)]
pub fn and_then<P, Q, T, U>(parser: P, next: fn(T) -> Q) -> impl Fn(&[u8]) -> Option<(U, &[u8])>
where
    P: Fn(&[u8]) -> Option<(T, &[u8])> + Copy,
    Q: Fn(&[u8]) -> Option<(U, &[u8])> + Copy,
{
    move |buf| {
        let (t, rest) = parser(buf)?;
        next(t)(rest)
    }
}

/// Alternative combinator - zero allocation
#[inline(always)]
pub fn or<P, Q, T>(first: P, second: Q) -> impl Fn(&[u8]) -> Option<(T, &[u8])>
where
    P: Fn(&[u8]) -> Option<(T, &[u8])> + Copy,
    Q: Fn(&[u8]) -> Option<(T, &[u8])> + Copy,
{
    move |buf| first(buf).or_else(|| second(buf))
}

/// Many combinator (requires alloc) - optimized
#[cfg(feature = "alloc")]
pub fn many<P, T>(parser: P, max: usize) -> impl Fn(&[u8]) -> Option<(crate::BoundedVecDyn<T>, &[u8])>
where
    P: Fn(&[u8]) -> Option<(T, &[u8])> + Copy,
    T: Clone,
{
    move |mut buf| {
        let mut vec = crate::BoundedVecDyn::new(max);
        while let Some((item, rest)) = parser(buf) {
            if vec.try_push(item).is_err() { return None; }
            buf = rest;
        }
        Some((vec, buf))
    }
}

/// Many array combinator - zero allocation (fixed capacity)
pub fn many_array<P, T, const N: usize>(parser: P) -> impl Fn(&[u8]) -> Option<(crate::BoundedVec<T, N>, &[u8])>
where
    P: Fn(&[u8]) -> Option<(T, &[u8])> + Copy,
{
    move |mut buf| {
        let mut vec = crate::BoundedVec::<T, N>::new();
        while let Some((item, rest)) = parser(buf) {
            if vec.try_push(item).is_err() { return None; }
            buf = rest;
        }
        Some((vec, buf))
    }
}

/// Length-prefixed sequence (requires alloc)
#[cfg(feature = "alloc")]
pub fn length_prefixed<P, T>(max_len: usize, item_parser: P) -> impl Fn(&[u8]) -> Option<(crate::BoundedVecDyn<T>, &[u8])>
where
    P: Fn(&[u8]) -> Option<(T, &[u8])> + Copy,
    T: Clone,
{
    move |buf| {
        if buf.len() < 4 { return None; }
        let len = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
        if len > max_len || len > buf.len() - 4 { return None; }
        let mut payload = &buf[4..4 + len];
        let mut vec = crate::BoundedVecDyn::new(len);
        while !payload.is_empty() {
            let (item, rest) = item_parser(payload)?;
            if vec.try_push(item).is_err() { return None; }
            payload = rest;
        }
        Some((vec, &buf[4 + len..]))
    }
}

/// Length-prefixed array - zero allocation
pub fn length_prefixed_array<P, T, const N: usize>(max_len: usize, item_parser: P) -> impl Fn(&[u8]) -> Option<(crate::BoundedVec<T, N>, &[u8])>
where
    P: Fn(&[u8]) -> Option<(T, &[u8])> + Copy,
{
    move |buf| {
        if buf.len() < 4 { return None; }
        let len = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
        if len > max_len || len > buf.len() - 4 { return None; }
        let mut payload = &buf[4..4 + len];
        let mut vec = crate::BoundedVec::<T, N>::new();
        while !payload.is_empty() {
            let (item, rest) = item_parser(payload)?;
            if vec.try_push(item).is_err() { return None; }
            payload = rest;
        }
        Some((vec, &buf[4 + len..]))
    }
}

// ============================================================================
// Optimized string parsing with stack buffer
// ============================================================================

/// Stack buffer for escaped string parsing (avoids heap allocation)
struct StringParseBuffer<const N: usize> {
    data: [u8; N],
    len: usize,
}

impl<const N: usize> StringParseBuffer<N> {
    #[inline(always)]
    fn new() -> Self {
        Self { data: [0; N], len: 0 }
    }
    
    #[inline(always)]
    fn push_byte(&mut self, b: u8) -> OptResult<(), ()> {
        if self.len >= N { return Err(()); }
        self.data[self.len] = b;
        self.len += 1;
        Ok(())
    }
    
    #[inline(always)]
    fn push_str(&mut self, s: &str) -> OptResult<(), ()> {
        let bytes = s.as_bytes();
        if self.len + bytes.len() > N { return Err(()); }
        self.data[self.len..self.len + bytes.len()].copy_from_slice(bytes);
        self.len += bytes.len();
        Ok(())
    }
    
    #[inline(always)]
    fn as_str(&self) -> &str {
        unsafe { core::str::from_utf8_unchecked(&self.data[..self.len]) }
    }
}

/// Optimized escaped string parsing with stack buffer and SIMD fast path
pub fn escaped_string_opt<const N: usize>(quote: u8) -> impl Fn(&[u8]) -> Option<(crate::BoundedString<N>, &[u8])> {
    move |buf| {
        if buf.is_empty() || buf[0] != quote { return None; }
        let mut buf = &buf[1..];
        let mut out = StringParseBuffer::<N>::new();
        
        #[cfg(target_feature = "sse2")]
        {
            // Fast path: find next escape or quote using SIMD
            while !buf.is_empty() {
                let len = buf.len();
                if len >= 16 {
                    unsafe {
                        let mut ptr = buf.as_ptr();
                        let end = ptr.add(len);
                        let quote_mask = _mm_set1_epi8(quote as i8);
                        let esc_mask = _mm_set1_epi8(b'\\' as i8);
                        
                        let mut pos = 0;
                        
                        while ptr < end {
                            let remaining = end as usize - ptr as usize;
                            let chunk = if remaining >= 16 {
                                _mm_loadu_si128(ptr.cast())
                            } else {
                                // Handle partial load
                                let mut tmp = [0u8; 16];
                                core::ptr::copy_nonoverlapping(ptr, tmp.as_mut_ptr(), remaining);
                                _mm_loadu_si128(tmp.as_ptr().cast())
                            };
                            
                            let is_quote = _mm_cmpeq_epi8(chunk, quote_mask);
                            let is_esc = _mm_cmpeq_epi8(chunk, esc_mask);
                            let combined = _mm_or_si128(is_quote, is_esc);
                            let mask = _mm_movemask_epi8(combined);
                            
                            if mask != 0 {
                                let first_special = mask.trailing_zeros() as usize;
                                if first_special < remaining {
                                    // Bulk copy all bytes up to special character
                                    let copy_len = first_special;
                                    if out.len + copy_len <= N {
                                        core::ptr::copy_nonoverlapping(
                                            buf.as_ptr().add(pos),
                                            out.data.as_mut_ptr().add(out.len),
                                            copy_len
                                        );
                                        out.len += copy_len;
                                    } else {
                                        return None;
                                    }
                                    pos += copy_len;
                                    buf = &buf[pos..];
                                    break;
                                }
                            } else {
                                // No special chars in this chunk, bulk copy
                                let copy_len = 16.min(remaining);
                                if out.len + copy_len <= N {
                                    core::ptr::copy_nonoverlapping(
                                        buf.as_ptr().add(pos),
                                        out.data.as_mut_ptr().add(out.len),
                                        copy_len
                                    );
                                    out.len += copy_len;
                                } else {
                                    return None;
                                }
                                pos += copy_len;
                                if pos >= len { 
                                    return None; // Unterminated string
                                }
                                ptr = ptr.add(16);
                                continue;
                            }
                        }
                        
                        continue;
                    }
                }
                
                // Scalar processing for remaining (< 16 bytes or after SIMD)
                while let Some(&b) = buf.first() {
                    if b == quote {
                        buf = &buf[1..];
                        let s = crate::BoundedString::<N>::from_str(out.as_str());
                        return Some((s, buf));
                    }
                    if b == b'\\' {
                        buf = &buf[1..];
                        let esc = buf.first().copied()?;
                        buf = &buf[1..];
                        
                        let ch = ESCAPE_TABLE[esc as usize];
                        if ch != 0 || esc == b'u' || esc == b'U' {
                            if esc == b'u' {
                                if buf.len() < 4 { return None; }
                                let code = parse_hex4(&buf[..4])?;
                                buf = &buf[4..];
                                let ch = core::char::from_u32(code)?;
                                let mut utf8 = [0u8; 4];
                                let encoded = ch.encode_utf8(&mut utf8);
                                out.push_str(encoded).ok()?;
                            } else if esc == b'U' {
                                if buf.is_empty() || buf[0] != b'{' { return None; }
                                buf = &buf[1..];
                                let end = buf.iter().position(|&b| b == b'}')?;
                                let code = parse_hex_var(&buf[..end])?;
                                if code > 0x10FFFF { return None; }
                                buf = &buf[end + 1..];
                                let ch = core::char::from_u32(code)?;
                                let mut utf8 = [0u8; 4];
                                let encoded = ch.encode_utf8(&mut utf8);
                                out.push_str(encoded).ok()?;
                            } else {
                                out.push_byte(ch).ok()?;
                            }
                        } else {
                            return None;
                        }
                    } else {
                        out.push_byte(b).ok()?;
                        buf = &buf[1..];
                    }
                }
            }
        }
        
        #[cfg(not(target_feature = "sse2"))]
        {
            while let Some(&b) = buf.first() {
                if b == quote {
                    buf = &buf[1..];
                    let s = crate::BoundedString::<N>::from_str(out.as_str());
                    return Some((s, buf));
                }
                if b == b'\\' {
                    buf = &buf[1..];
                    let esc = buf.first().copied()?;
                    buf = &buf[1..];
                    
                    let ch = ESCAPE_TABLE[esc as usize];
                    if ch != 0 || esc == b'u' || esc == b'U' {
                        if esc == b'u' {
                            if buf.len() < 4 { return None; }
                            let code = parse_hex4(&buf[..4])?;
                            buf = &buf[4..];
                            let ch = core::char::from_u32(code)?;
                            let mut utf8 = [0u8; 4];
                            let encoded = ch.encode_utf8(&mut utf8);
                            out.push_str(encoded).ok()?;
                        } else if esc == b'U' {
                            if buf.is_empty() || buf[0] != b'{' { return None; }
                            buf = &buf[1..];
                            let end = buf.iter().position(|&b| b == b'}')?;
                            let code = parse_hex_var(&buf[..end])?;
                            if code > 0x10FFFF { return None; }
                            buf = &buf[end + 1..];
                            let ch = core::char::from_u32(code)?;
                            let mut utf8 = [0u8; 4];
                            let encoded = ch.encode_utf8(&mut utf8);
                            out.push_str(encoded).ok()?;
                        } else {
                            out.push_byte(ch).ok()?;
                        }
                    } else {
                        return None;
                    }
                } else {
                    out.push_byte(b).ok()?;
                    buf = &buf[1..];
                }
            }
        }
        
        None
    }
}

/// Fast hex parsing for 4 digits - branchless
#[inline(always)]
fn parse_hex4(bytes: &[u8]) -> Option<u32> {
    let b0 = HEX_VAL_TABLE[bytes[0] as usize];
    let b1 = HEX_VAL_TABLE[bytes[1] as usize];
    let b2 = HEX_VAL_TABLE[bytes[2] as usize];
    let b3 = HEX_VAL_TABLE[bytes[3] as usize];
    if (b0 | b1 | b2 | b3) == 0xFF {
        return None;
    }
    Some(((b0 as u32) << 12) | ((b1 as u32) << 8) | ((b2 as u32) << 4) | (b3 as u32))
}

/// Fast variable-length hex parsing (1-6 digits) - unrolled
#[inline(always)]
fn parse_hex_var(bytes: &[u8]) -> Option<u32> {
    if bytes.len() > 6 { return None; }
    let mut result = 0u32;
    for &b in bytes {
        let v = HEX_VAL_TABLE[b as usize];
        if v == 0xFF { return None; }
        result = (result << 4) | v as u32;
    }
    Some(result)
}

// ============================================================================
// SIMD-accelerated number parsing
// ============================================================================

/// Optimized number string parsing with SIMD digit detection
pub fn number_string_opt<const N: usize>() -> impl Fn(&[u8]) -> Option<(crate::BoundedString<N>, &[u8])> {
    move |buf| {
        let mut out = StringParseBuffer::<N>::new();
        let mut pos = 0;
        let len = buf.len();
        
        if pos < len && (buf[pos] == b'+' || buf[pos] == b'-') {
            out.push_byte(buf[pos]).ok()?;
            pos += 1;
        }
        
        if pos + 1 < len && buf[pos] == b'0' {
            match buf[pos + 1] {
                b'x' | b'X' => {
                    out.push_str("0x").ok()?;
                    pos += 2;
                    // Fast hex digit parsing
                    while pos < len {
                        let v = HEX_VAL_TABLE[buf[pos] as usize];
                        if v == 0xFF { break; }
                        out.push_byte(if v < 10 { v + b'0' } else { v - 10 + b'A' }).ok()?;
                        pos += 1;
                    }
                    if pos <= 2 { return None; }
                    return Some((crate::BoundedString::<N>::from_str(out.as_str()), &buf[pos..]));
                }
                b'o' | b'O' => {
                    out.push_str("0o").ok()?;
                    pos += 2;
                    while pos < len && (buf[pos] >= b'0' && buf[pos] <= b'7') {
                        out.push_byte(buf[pos]).ok()?;
                        pos += 1;
                    }
                    if pos <= 2 { return None; }
                    return Some((crate::BoundedString::<N>::from_str(out.as_str()), &buf[pos..]));
                }
                b'b' | b'B' => {
                    out.push_str("0b").ok()?;
                    pos += 2;
                    while pos < len && (buf[pos] == b'0' || buf[pos] == b'1') {
                        out.push_byte(buf[pos]).ok()?;
                        pos += 1;
                    }
                    if pos <= 2 { return None; }
                    return Some((crate::BoundedString::<N>::from_str(out.as_str()), &buf[pos..]));
                }
                _ => {}
            }
        }
        
        #[cfg(target_feature = "sse2")]
        {
            // SIMD-accelerated digit parsing
            while pos + 16 <= len {
                unsafe {
                    let ptr = buf.as_ptr().add(pos);
                    let chunk = _mm_loadu_si128(ptr.cast());
                    let zero = _mm_set1_epi8(b'0' as i8);
                    let nine = _mm_set1_epi8(b'9' as i8);
                    let ge_zero = _mm_cmpgt_epi8(chunk, _mm_sub_epi8(zero, _mm_set1_epi8(1)));
                    let le_nine = _mm_cmpgt_epi8(nine, chunk);
                    let is_digit = _mm_and_si128(ge_zero, le_nine);
                    let mask = _mm_movemask_epi8(is_digit);
                    
                    if mask == 0xFFFF {
                        // All 16 are digits - fast copy
                        core::ptr::copy_nonoverlapping(ptr, out.data.as_mut_ptr().add(out.len), 16);
                        out.len += 16;
                        pos += 16;
                    } else if mask != 0 {
                        // Some digits - find first non-digit
                        let first_non_digit = (!mask).trailing_zeros() as usize;
                        let digit_count = first_non_digit;
                        if digit_count > 0 {
                            core::ptr::copy_nonoverlapping(ptr, out.data.as_mut_ptr().add(out.len), digit_count);
                            out.len += digit_count;
                            pos += digit_count;
                        }
                        break;
                    } else {
                        // No digits
                        break;
                    }
                }
            }
        }
        
        // Scalar digit parsing
        while pos < len {
            let b = buf[pos];
            if !ASCII_DIGIT_TABLE[b as usize] { break; }
            out.push_byte(b).ok()?;
            pos += 1;
        }
        
        if pos < len && buf[pos] == b'.' {
            out.push_byte(b'.').ok()?;
            pos += 1;
            while pos < len && ASCII_DIGIT_TABLE[buf[pos] as usize] {
                out.push_byte(buf[pos]).ok()?;
                pos += 1;
            }
        }
        
        if pos < len && (buf[pos] == b'e' || buf[pos] == b'E') {
            out.push_byte(b'e').ok()?;
            pos += 1;
            if pos < len && (buf[pos] == b'+' || buf[pos] == b'-') {
                out.push_byte(buf[pos]).ok()?;
                pos += 1;
            }
            let mut exp_digits = false;
            while pos < len && ASCII_DIGIT_TABLE[buf[pos] as usize] {
                out.push_byte(buf[pos]).ok()?;
                pos += 1;
                exp_digits = true;
            }
            if !exp_digits { return None; }
        }
        
        if pos == 0 || (pos == 1 && (buf[0] == b'+' || buf[0] == b'-')) { return None; }
        Some((crate::BoundedString::<N>::from_str(out.as_str()), &buf[pos..]))
    }
}

/// Fast identifier parsing with SIMD
pub fn identifier_opt<const N: usize>() -> impl Fn(&[u8]) -> Option<(crate::BoundedString<N>, &[u8])> {
    move |buf| {
        let mut out = StringParseBuffer::<N>::new();
        let mut pos = 0;
        let len = buf.len();
        
        let first = buf.first().copied()?;
        if !IDENT_START_TABLE[first as usize] { return None; }
        out.push_byte(first).ok()?;
        pos = 1;
        
        #[cfg(target_feature = "sse2")]
        {
            // SIMD-accelerated identifier continuation parsing
            while pos + 16 <= len {
                unsafe {
                    let ptr = buf.as_ptr().add(pos);
                    let chunk = _mm_loadu_si128(ptr.cast());
                    
                    // Check for valid identifier chars (A-Z, a-z, 0-9, _)
                    // Use range checks: ('A' <= c <= 'Z') || ('a' <= c <= 'z') || ('0' <= c <= '9') || c == '_'
                    let is_upper_ge = _mm_cmpgt_epi8(chunk, _mm_set1_epi8(b'A' as i8 - 1));
                    let is_upper_le = _mm_cmpgt_epi8(_mm_set1_epi8(b'Z' as i8), chunk);
                    let is_upper = _mm_and_si128(is_upper_ge, is_upper_le);
                    
                    let is_lower_ge = _mm_cmpgt_epi8(chunk, _mm_set1_epi8(b'a' as i8 - 1));
                    let is_lower_le = _mm_cmpgt_epi8(_mm_set1_epi8(b'z' as i8), chunk);
                    let is_lower = _mm_and_si128(is_lower_ge, is_lower_le);
                    
                    let is_digit_ge = _mm_cmpgt_epi8(chunk, _mm_set1_epi8(b'0' as i8 - 1));
                    let is_digit_le = _mm_cmpgt_epi8(_mm_set1_epi8(b'9' as i8), chunk);
                    let is_digit = _mm_and_si128(is_digit_ge, is_digit_le);
                    
                    let is_underscore = _mm_cmpeq_epi8(chunk, _mm_set1_epi8(b'_' as i8));
                    
                    let combined = _mm_or_si128(is_upper, _mm_or_si128(is_lower, _mm_or_si128(is_digit, is_underscore)));
                    let mask = _mm_movemask_epi8(combined);
                    
                    if mask == 0xFFFF {
                        core::ptr::copy_nonoverlapping(ptr, out.data.as_mut_ptr().add(out.len), 16);
                        out.len += 16;
                        pos += 16;
                    } else if mask != 0 {
                        let first_invalid = (!mask).trailing_zeros() as usize;
                        if first_invalid > 0 {
                            core::ptr::copy_nonoverlapping(ptr, out.data.as_mut_ptr().add(out.len), first_invalid);
                            out.len += first_invalid;
                            pos += first_invalid;
                        }
                        break;
                    } else {
                        break;
                    }
                }
            }
        }
        
        while pos < len {
            let b = buf[pos];
            if !IDENT_CONT_TABLE[b as usize] { break; }
            out.push_byte(b).ok()?;
            pos += 1;
        }
        
        Some((crate::BoundedString::<N>::from_str(out.as_str()), &buf[pos..]))
    }
}

// ============================================================================
// Optimized JSON parser (arena-based for no_std recursive parsing)
// ============================================================================

/// JSON value with arena allocator (no Box overhead)
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValueArena<'a, const N: usize, const M: usize> {
    /// JSON null value
    Null,
    /// JSON boolean value
    Bool(bool),
    /// JSON number as string
    Number(crate::BoundedString<N>),
    /// JSON string value
    String(crate::BoundedString<N>),
    /// JSON array value
    Array(crate::BoundedVec<&'a JsonValueArena<'a, N, M>, M>),
    /// JSON object value
    Object(crate::BoundedVec<(crate::BoundedString<N>, &'a JsonValueArena<'a, N, M>), M>),
}

impl<'a, const N: usize, const M: usize> Default for JsonValueArena<'a, N, M> {
    fn default() -> Self {
        JsonValueArena::Null
    }
}

/// Fast JSON string parser (reuses escaped_string_opt)
pub fn json_string_opt<const N: usize>() -> impl Fn(&[u8]) -> Option<(crate::BoundedString<N>, &[u8])> {
    escaped_string_opt::<N>(b'"')
}

/// Fast JSON number parser (reuses number_string_opt)
pub fn json_number_opt<const N: usize>() -> impl Fn(&[u8]) -> Option<(crate::BoundedString<N>, &[u8])> {
    number_string_opt::<N>()
}

/// Fast JSON bool/null parser (returns simple enum without recursion)
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum JsonAtom {
    /// JSON null value
    Null,
    /// JSON boolean value
    Bool(bool),
}

/// Fast JSON atom parser with branchless comparison
#[inline(always)]
pub fn json_atom_opt() -> impl Fn(&[u8]) -> Option<(JsonAtom, &[u8])> {
    |buf| {
        if buf.len() >= 4 {
            // Use 32-bit comparison for "true" and "null"
            let val = unsafe { core::ptr::read_unaligned(buf.as_ptr() as *const u32) };
            if val == u32::from_le_bytes(*b"true") {
                return Some((JsonAtom::Bool(true), &buf[4..]));
            }
            if val == u32::from_le_bytes(*b"null") {
                return Some((JsonAtom::Null, &buf[4..]));
            }
        }
        if buf.len() >= 5 {
            // Check "false" with 32-bit + 8-bit
            let val32 = unsafe { core::ptr::read_unaligned(buf.as_ptr() as *const u32) };
            let val8 = buf[4];
            if val32 == u32::from_le_bytes(*b"fals") && val8 == b'e' {
                return Some((JsonAtom::Bool(false), &buf[5..]));
            }
        }
        None
    }
}

/// Parse JSON atom (null, true, false) using arena
fn parse_json_atom_arena<'a, 'b, const N: usize, const M: usize, const A: usize>(
    arena: &'a ParseArena<A>,
    buf: &'b [u8],
) -> Option<(&'a JsonValueArena<'a, N, M>, &'b [u8])> {
    if buf.len() >= 4 {
        let val = unsafe { core::ptr::read_unaligned(buf.as_ptr() as *const u32) };
        if val == u32::from_le_bytes(*b"null") {
            // Null and Bool have align 1
            let val = arena.alloc_aligned::<_, 1>(JsonValueArena::Null)?;
            return Some((val, &buf[4..]));
        }
        if val == u32::from_le_bytes(*b"true") {
            let val = arena.alloc_aligned::<_, 1>(JsonValueArena::Bool(true))?;
            return Some((val, &buf[4..]));
        }
    }
    if buf.len() >= 5 {
        let val32 = unsafe { core::ptr::read_unaligned(buf.as_ptr() as *const u32) };
        let val8 = buf[4];
        if val32 == u32::from_le_bytes(*b"fals") && val8 == b'e' {
            let val = arena.alloc_aligned::<_, 1>(JsonValueArena::Bool(false))?;
            return Some((val, &buf[5..]));
        }
    }
    None
}

/// Parse JSON string using arena
fn parse_json_string_arena<'a, 'b, const N: usize, const M: usize, const A: usize>(
    arena: &'a ParseArena<A>,
    buf: &'b [u8],
) -> Option<(&'a JsonValueArena<'a, N, M>, &'b [u8])> {
    let str_parser = json_string_opt::<N>();
    str_parser(buf).and_then(|(s, rest)| {
        // BoundedString has align 8
        let val = arena.alloc_aligned::<_, 8>(JsonValueArena::String(s))?;
        Some((val, rest))
    })
}

/// Parse JSON number using arena
fn parse_json_number_arena<'a, 'b, const N: usize, const M: usize, const A: usize>(
    arena: &'a ParseArena<A>,
    buf: &'b [u8],
) -> Option<(&'a JsonValueArena<'a, N, M>, &'b [u8])> {
    let num_parser = json_number_opt::<N>();
    num_parser(buf).and_then(|(n, rest)| {
        // BoundedString has align 8
        let val = arena.alloc_aligned::<_, 8>(JsonValueArena::Number(n))?;
        Some((val, rest))
    })
}

/// Parse JSON array using arena
fn parse_json_array_arena<'a, 'b, const N: usize, const M: usize, const A: usize>(
    arena: &'a ParseArena<A>,
    buf: &'b [u8],
    max_depth: usize,
) -> Option<(&'a JsonValueArena<'a, N, M>, &'b [u8])> {
    if buf.is_empty() || buf[0] != b'[' { return None; }
    let mut buf = &buf[1..];
    let mut arr = crate::BoundedVec::<&'a JsonValueArena<'a, N, M>, M>::new();
    
    buf = skip_whitespace(buf);
    
    if buf.first() == Some(&b']') {
        let val = arena.alloc_aligned::<_, 8>(JsonValueArena::Array(arr))?;
        return Some((val, &buf[1..]));
    }
    
    loop {
        let (val, rest) = parse_json_value_arena(arena, buf, max_depth)?;
        if arr.try_push(val).is_err() { return None; }
        buf = rest;
        
        buf = skip_whitespace(buf);
        
        if buf.first() == Some(&b']') {
            let val = arena.alloc_aligned::<_, 8>(JsonValueArena::Array(arr))?;
            return Some((val, &buf[1..]));
        }
        if buf.first() == Some(&b',') {
            buf = &buf[1..];
            buf = skip_whitespace(buf);
            continue;
        }
        return None;
    }
}

/// Parse JSON object using arena
fn parse_json_object_arena<'a, 'b, const N: usize, const M: usize, const A: usize>(
    arena: &'a ParseArena<A>,
    buf: &'b [u8],
    max_depth: usize,
) -> Option<(&'a JsonValueArena<'a, N, M>, &'b [u8])> {
    if buf.is_empty() || buf[0] != b'{' { return None; }
    let mut buf = &buf[1..];
    let mut obj = crate::BoundedVec::<(crate::BoundedString<N>, &'a JsonValueArena<'a, N, M>), M>::new();
    
    buf = skip_whitespace(buf);
    
    if buf.first() == Some(&b'}') {
        let val = arena.alloc_aligned::<_, 8>(JsonValueArena::Object(obj))?;
        return Some((val, &buf[1..]));
    }
    
    let key_parser = json_string_opt::<N>();
    
    loop {
        let (key, rest) = key_parser(buf)?;
        buf = rest;
        
        buf = skip_whitespace(buf);
        if buf.first() != Some(&b':') { return None; }
        buf = &buf[1..];
        
        buf = skip_whitespace(buf);
        
        let (val, rest) = parse_json_value_arena(arena, buf, max_depth)?;
        if obj.try_push((key, val)).is_err() { return None; }
        buf = rest;
        
        buf = skip_whitespace(buf);
        
        if buf.first() == Some(&b'}') {
            let val = arena.alloc_aligned::<_, 8>(JsonValueArena::Object(obj))?;
            return Some((val, &buf[1..]));
        }
        if buf.first() == Some(&b',') {
            buf = &buf[1..];
            buf = skip_whitespace(buf);
            continue;
        }
        return None;
    }
}

/// Parse JSON value using arena allocator (direct function, not closure)
pub fn parse_json_value_arena<'a, 'b, const N: usize, const M: usize, const A: usize>(
    arena: &'a ParseArena<A>,
    buf: &'b [u8],
    max_depth: usize,
) -> Option<(&'a JsonValueArena<'a, N, M>, &'b [u8])> {
    let mut buf = skip_whitespace(buf);
    
    if buf.is_empty() { return None; }
    
    // Fast path for structural characters
    let struct_type = JSON_STRUCT_TABLE[buf[0] as usize];
    match struct_type {
        0 => {
            // Not a structural char - could be atom, string, or number
            let c = buf[0];
            if c == b'"' {
                parse_json_string_arena(arena, buf)
            } else if NUMBER_START_TABLE[c as usize] || ASCII_DIGIT_TABLE[c as usize] {
                parse_json_number_arena(arena, buf)
            } else {
                parse_json_atom_arena(arena, buf)
            }
        }
        1 => parse_json_object_arena(arena, buf, max_depth), // {
        3 => parse_json_array_arena(arena, buf, max_depth),   // [
        _ => None,
    }
}

/// Top-level JSON parser using arena
pub fn parse_json_arena<'a, 'b, const N: usize, const M: usize, const A: usize>(
    arena: &'a ParseArena<A>,
    buf: &'b [u8],
    max_depth: usize,
) -> Option<(&'a JsonValueArena<'a, N, M>, &'b [u8])> {
    parse_json_value_arena(arena, buf, max_depth)
}

// ============================================================================
// Arena allocator for recursive types (alternative to Box)
// ============================================================================

/// Simple bump allocator for recursive JSON/TOML/YAML values.
/// Uses UnsafeCell for interior mutability to allow allocation from shared references.
pub struct ParseArena<const CAPACITY: usize> {
    buffer: core::cell::UnsafeCell<[u8; CAPACITY]>,
    offset: core::cell::Cell<usize>,
}

impl<const CAPACITY: usize> ParseArena<CAPACITY> {
    /// Create a new empty arena
    pub const fn new() -> Self {
        Self {
            buffer: core::cell::UnsafeCell::new([0; CAPACITY]),
            offset: core::cell::Cell::new(0),
        }
    }
    
    /// Allocate a value in the arena, returning an immutable reference.
    /// Takes &self instead of &mut self thanks to UnsafeCell interior mutability.
    #[inline(always)]
    pub fn alloc<'a, T>(&'a self, value: T) -> Option<&'a T> {
        let size = core::mem::size_of::<T>();
        let align = core::mem::align_of::<T>();
        
        let offset = self.offset.get();
        // Fast alignment: (offset + align - 1) & !(align - 1)
        // For power-of-2 align, this is: (offset + align - 1) & -align
        let aligned_offset = (offset + align - 1) & !(align - 1);
        
        if aligned_offset + size > CAPACITY {
            return None;
        }
        
        let ptr = unsafe { (*self.buffer.get()).as_mut_ptr().add(aligned_offset) as *mut T };
        self.offset.set(aligned_offset + size);
        
        unsafe {
            core::ptr::write(ptr, value);
            Some(&*ptr)
        }
    }
    
    /// Fast allocation for types with known alignment (1, 2, 4, 8)
    /// Avoids runtime align_of calculation
    #[inline(always)]
    pub fn alloc_aligned<'a, T, const ALIGN: usize>(&'a self, value: T) -> Option<&'a T> {
        let size = core::mem::size_of::<T>();
        debug_assert!(core::mem::align_of::<T>() <= ALIGN);
        
        let offset = self.offset.get();
        let aligned_offset = (offset + ALIGN - 1) & !(ALIGN - 1);
        
        if aligned_offset + size > CAPACITY {
            return None;
        }
        
        let ptr = unsafe { (*self.buffer.get()).as_mut_ptr().add(aligned_offset) as *mut T };
        self.offset.set(aligned_offset + size);
        
        unsafe {
            core::ptr::write(ptr, value);
            Some(&*ptr)
        }
    }
    
    /// Reset the arena to empty state
    #[inline(always)]
    pub fn reset(&self) {
        self.offset.set(0);
    }
    
    /// Get current offset (for debugging/checkpointing)
    #[inline(always)]
    pub fn offset(&self) -> usize {
        self.offset.get()
    }
    
    /// Set offset directly (for checkpoint/restore)
    #[inline(always)]
    pub fn set_offset(&self, offset: usize) {
        self.offset.set(offset);
    }
}

#[cfg(feature = "alloc")]
/// Dynamic JSON value
pub enum JsonValueDynOpt {
    /// JSON null value
    Null,
    /// JSON boolean value
    Bool(bool),
    /// JSON number as string
    Number(crate::BoundedStringDyn),
    /// JSON string value
    String(crate::BoundedStringDyn),
    /// JSON array value
    Array(crate::BoundedVecDyn<JsonValueDynOpt>),
    /// JSON object value
    Object(crate::BoundedVecDyn<(crate::BoundedStringDyn, JsonValueDynOpt)>),
}

#[cfg(feature = "alloc")]
/// Dynamic JSON parser
pub fn parse_json_dyn_opt(
    buf: &[u8],
    max_depth: usize,
    max_str_len: usize,
    max_items: usize,
) -> Option<(JsonValueDynOpt, &[u8])> {
    /// Dynamic escaped string parser
    fn escaped_string_dyn_parser(max_len: usize) -> impl Fn(&[u8]) -> Option<(crate::BoundedStringDyn, &[u8])> {
        move |buf| {
            if buf.is_empty() || buf[0] != b'"' { return None; }
            let mut buf = &buf[1..];
            let mut out = crate::BoundedStringDyn::new(max_len);
            
            while let Some(&b) = buf.first() {
                if b == b'"' {
                    buf = &buf[1..];
                    return Some((out, buf));
                }
                if b == b'\\' {
                    buf = &buf[1..];
                    let esc = buf.first().copied()?;
                    buf = &buf[1..];
                    
                    let ch = ESCAPE_TABLE[esc as usize];
                    if ch != 0 || esc == b'u' || esc == b'U' {
                        if esc == b'u' {
                            if buf.len() < 4 { return None; }
                            let code = parse_hex4(&buf[..4])?;
                            buf = &buf[4..];
                            let ch = core::char::from_u32(code)?;
                            let mut utf8 = [0u8; 4];
                            let encoded = ch.encode_utf8(&mut utf8);
                            out.try_push_str(encoded).ok()?;
                        } else if esc == b'U' {
                            if buf.is_empty() || buf[0] != b'{' { return None; }
                            buf = &buf[1..];
                            let end = buf.iter().position(|&b| b == b'}')?;
                            let code = parse_hex_var(&buf[..end])?;
                            if code > 0x10FFFF { return None; }
                            buf = &buf[end + 1..];
                            let ch = core::char::from_u32(code)?;
                            let mut utf8 = [0u8; 4];
                            let encoded = ch.encode_utf8(&mut utf8);
                            out.try_push_str(encoded).ok()?;
                        } else {
                            out.try_push_str(&(ch as char).to_string()).ok()?;
                        }
                    } else {
                        return None;
                    }
                } else {
                    out.try_push_str(&(b as char).to_string()).ok()?;
                    buf = &buf[1..];
                }
            }
            None
        }
    }
    
    /// Dynamic number string parser
    fn number_string_dyn_parser(max_len: usize) -> impl Fn(&[u8]) -> Option<(crate::BoundedStringDyn, &[u8])> {
        move |buf| {
            let mut out = crate::BoundedStringDyn::new(max_len);
            let mut pos = 0;
            let len = buf.len();
            
            if pos < len && (buf[pos] == b'+' || buf[pos] == b'-') {
                out.try_push_str(&(buf[pos] as char).to_string()).ok()?;
                pos += 1;
            }
            
            if pos + 1 < len && buf[pos] == b'0' {
                match buf[pos + 1] {
                    b'x' | b'X' => {
                        out.try_push_str("0x").ok()?;
                        pos += 2;
                        while pos < len {
                            let v = HEX_VAL_TABLE[buf[pos] as usize];
                            if v == 0xFF { break; }
                            out.try_push_str(&(if v < 10 { (v + b'0') as char } else { (v - 10 + b'A') as char }).to_string()).ok()?;
                            pos += 1;
                        }
                        if pos <= 2 { return None; }
                        return Some((out, &buf[pos..]));
                    }
                    b'o' | b'O' => {
                        out.try_push_str("0o").ok()?;
                        pos += 2;
                        while pos < len && buf[pos] >= b'0' && buf[pos] <= b'7' {
                            out.try_push_str(&(buf[pos] as char).to_string()).ok()?;
                            pos += 1;
                        }
                        if pos <= 2 { return None; }
                        return Some((out, &buf[pos..]));
                    }
                    b'b' | b'B' => {
                        out.try_push_str("0b").ok()?;
                        pos += 2;
                        while pos < len && (buf[pos] == b'0' || buf[pos] == b'1') {
                            out.try_push_str(&(buf[pos] as char).to_string()).ok()?;
                            pos += 1;
                        }
                        if pos <= 2 { return None; }
                        return Some((out, &buf[pos..]));
                    }
                    _ => {}
                }
            }
            
            let mut has_digits = false;
            
            while pos < len && ASCII_DIGIT_TABLE[buf[pos] as usize] {
                out.try_push_str(&(buf[pos] as char).to_string()).ok()?;
                pos += 1;
                has_digits = true;
            }
            
            if pos < len && buf[pos] == b'.' {
                out.try_push_str(".").ok()?;
                pos += 1;
                while pos < len && ASCII_DIGIT_TABLE[buf[pos] as usize] {
                    out.try_push_str(&(buf[pos] as char).to_string()).ok()?;
                    pos += 1;
                    has_digits = true;
                }
            }
            
            if pos < len && (buf[pos] == b'e' || buf[pos] == b'E') {
                out.try_push_str("e").ok()?;
                pos += 1;
                if pos < len && (buf[pos] == b'+' || buf[pos] == b'-') {
                    out.try_push_str(&(buf[pos] as char).to_string()).ok()?;
                    pos += 1;
                }
                let mut exp_digits = false;
                while pos < len && ASCII_DIGIT_TABLE[buf[pos] as usize] {
                    out.try_push_str(&(buf[pos] as char).to_string()).ok()?;
                    pos += 1;
                    exp_digits = true;
                }
                if !exp_digits { return None; }
            }
            
            if !has_digits { return None; }
            Some((out, &buf[pos..]))
        }
    }
    
    fn parse_json_dyn_inner(
        buf: &[u8],
        depth: usize,
        max_depth: usize,
        max_str_len: usize,
        max_items: usize,
    ) -> Option<(JsonValueDynOpt, &[u8])> {
        if depth > max_depth { return None; }
        
        let mut buf = skip_whitespace(buf);
        
        if buf.is_empty() { return None; }
        
        match buf[0] {
            b'n' => {
                if buf.len() >= 4 && &buf[..4] == b"null" {
                    Some((JsonValueDynOpt::Null, &buf[4..]))
                } else { None }
            }
            b't' => {
                if buf.len() >= 4 && &buf[..4] == b"true" {
                    Some((JsonValueDynOpt::Bool(true), &buf[4..]))
                } else { None }
            }
            b'f' => {
                if buf.len() >= 5 && &buf[..5] == b"false" {
                    Some((JsonValueDynOpt::Bool(false), &buf[5..]))
                } else { None }
            }
            b'"' => {
                let parser = escaped_string_dyn_parser(max_str_len);
                parser(buf).map(|(s, rest)| (JsonValueDynOpt::String(s), rest))
            }
            b'[' => {
                let mut buf = &buf[1..];
                let mut vec = crate::BoundedVecDyn::new(max_items);
                
                buf = skip_whitespace(buf);
                
                if buf.first() == Some(&b']') {
                    return Some((JsonValueDynOpt::Array(vec), &buf[1..]));
                }
                
                loop {
                    let (val, rest) = parse_json_dyn_inner(buf, depth + 1, max_depth, max_str_len, max_items)?;
                    if vec.try_push(val).is_err() { return None; }
                    buf = rest;
                    
                    buf = skip_whitespace(buf);
                    
                    if buf.first() == Some(&b']') {
                        return Some((JsonValueDynOpt::Array(vec), &buf[1..]));
                    }
                    if buf.first() == Some(&b',') {
                        buf = &buf[1..];
                        buf = skip_whitespace(buf);
                        continue;
                    }
                    return None;
                }
            }
            b'{' => {
                let mut buf = &buf[1..];
                let mut obj = crate::BoundedVecDyn::new(max_items);
                
                buf = skip_whitespace(buf);
                
                if buf.first() == Some(&b'}') {
                    return Some((JsonValueDynOpt::Object(obj), &buf[1..]));
                }
                
                let key_parser = escaped_string_dyn_parser(max_str_len);
                
                loop {
                    let (key, rest) = key_parser(buf)?;
                    buf = rest;
                    
                    buf = skip_whitespace(buf);
                    if buf.first() != Some(&b':') { return None; }
                    buf = &buf[1..];
                    
                    buf = skip_whitespace(buf);
                    
                    let (val, rest) = parse_json_dyn_inner(buf, depth + 1, max_depth, max_str_len, max_items)?;
                    if obj.try_push((key, val)).is_err() { return None; }
                    buf = rest;
                    
                    buf = skip_whitespace(buf);
                    
                    if buf.first() == Some(&b'}') {
                        return Some((JsonValueDynOpt::Object(obj), &buf[1..]));
                    }
                    if buf.first() == Some(&b',') {
                        buf = &buf[1..];
                        buf = skip_whitespace(buf);
                        continue;
                    }
                    return None;
                }
            }
            b'-' | b'0'..=b'9' => {
                let parser = number_string_dyn_parser(max_str_len);
                parser(buf).map(|(n, rest)| (JsonValueDynOpt::Number(n), rest))
            }
            _ => None,
        }
    }
    
    parse_json_dyn_inner(buf, 0, max_depth, max_str_len, max_items)
}

// ============================================================================
// Additional SIMD utilities for external use
// ============================================================================

/// SIMD-accelerated memchr - find first occurrence of byte
#[cfg(all(target_feature = "sse2", target_arch = "x86_64"))]
#[inline(always)]
pub unsafe fn simd_memchr(haystack: &[u8], needle: u8) -> Option<usize> {
    let mut ptr = haystack.as_ptr();
    let end = haystack.as_ptr().add(haystack.len());
    let needle_vec = _mm_set1_epi8(needle as i8);
    
    while end as usize - ptr as usize >= 16 {
        let chunk = _mm_loadu_si128(ptr.cast());
        let matches = _mm_cmpeq_epi8(chunk, needle_vec);
        let mask = _mm_movemask_epi8(matches);
        if mask != 0 {
            return Some(ptr as usize - haystack.as_ptr() as usize + mask.trailing_zeros() as usize);
        }
        ptr = ptr.add(16);
    }
    
    // Scalar tail
    let remaining = end as usize - ptr as usize;
    for i in 0..remaining {
        if unsafe { *ptr.add(i) } == needle {
            return Some(ptr as usize - haystack.as_ptr() as usize + i);
        }
    }
    None
}

/// Scalar fallback for memchr
#[inline(always)]
pub fn memchr(haystack: &[u8], needle: u8) -> Option<usize> {
    haystack.iter().position(|&b| b == needle)
}

/// SIMD-accelerated find any of multiple bytes
#[cfg(all(target_feature = "sse2", target_arch = "x86_64"))]
#[inline(always)]
pub unsafe fn simd_find_any(haystack: &[u8], needles: &[u8; 16]) -> Option<usize> {
    let mut ptr = haystack.as_ptr();
    let end = haystack.as_ptr().add(haystack.len());
    let needle_vec = _mm_loadu_si128(needles.as_ptr().cast());
    
    while end as usize - ptr as usize >= 16 {
        let chunk = _mm_loadu_si128(ptr.cast());
        let matches = _mm_cmpeq_epi8(chunk, needle_vec);
        let mask = _mm_movemask_epi8(matches);
        if mask != 0 {
            return Some(ptr as usize - haystack.as_ptr() as usize + mask.trailing_zeros() as usize);
        }
        ptr = ptr.add(16);
    }
    None
}

/// Count occurrences of a byte using SIMD
#[cfg(all(target_feature = "sse2", target_arch = "x86_64"))]
#[inline(always)]
pub unsafe fn simd_count(haystack: &[u8], needle: u8) -> usize {
    let mut ptr = haystack.as_ptr();
    let end = haystack.as_ptr().add(haystack.len());
    let needle_vec = _mm_set1_epi8(needle as i8);
    let mut count = 0usize;
    
    while end as usize - ptr as usize >= 16 {
        let chunk = _mm_loadu_si128(ptr.cast());
        let matches = _mm_cmpeq_epi8(chunk, needle_vec);
        let mask = _mm_movemask_epi8(matches);
        count += mask.count_ones() as usize;
        ptr = ptr.add(16);
    }
    
    // Scalar tail
    let remaining = end as usize - ptr as usize;
    for i in 0..remaining {
        if unsafe { *ptr.add(i) } == needle {
            count += 1;
        }
    }
    count
}

// ============================================================================
// Optimized YAML parsers
// ============================================================================

/// Pre-computed lookup for YAML plain scalar termination characters
/// Characters that end a plain (unquoted) scalar
pub const YAML_PLAIN_TERM_TABLE: [bool; 256] = {
    let mut table = [false; 256];
    table[b' ' as usize] = true;
    table[b'\t' as usize] = true;
    table[b'\n' as usize] = true;
    table[b'\r' as usize] = true;
    table[b':' as usize] = true;
    table[b',' as usize] = true;
    table[b'[' as usize] = true;
    table[b']' as usize] = true;
    table[b'{' as usize] = true;
    table[b'}' as usize] = true;
    table[b'#' as usize] = true;
    table[b'&' as usize] = true;
    table[b'*' as usize] = true;
    table[b'!' as usize] = true;
    table[b'|' as usize] = true;
    table[b'>' as usize] = true;
    table[b'\'' as usize] = true;
    table[b'"' as usize] = true;
    table
};

/// Optimized YAML plain scalar parser using lookup table and SIMD whitespace skipping
pub fn yaml_plain_scalar_opt<const N: usize>() -> impl Fn(&[u8]) -> Option<(crate::BoundedString<N>, &[u8])> {
    move |buf| {
        let buf = skip_whitespace(buf);
        if buf.is_empty() { return None; }
        
        let mut out = StringParseBuffer::<N>::new();
        let mut pos = 0;
        let len = buf.len();
        let ptr = buf.as_ptr();
        
        // Fast path: find first termination character
        #[cfg(target_feature = "sse2")]
        {
            if len >= 16 {
                unsafe {
                    let mut p = ptr;
                    let end = ptr.add(len);
                    
                    while end as usize - p as usize >= 16 {
                        let chunk = _mm_loadu_si128(p.cast());
                        
                        // Check for any termination character using a pre-computed mask
                        // We'll use a range check approach for ASCII
                        let space_mask = _mm_cmpeq_epi8(chunk, _mm_set1_epi8(b' ' as i8));
                        let tab_mask = _mm_cmpeq_epi8(chunk, _mm_set1_epi8(b'\t' as i8));
                        let nl_mask = _mm_cmpeq_epi8(chunk, _mm_set1_epi8(b'\n' as i8));
                        let cr_mask = _mm_cmpeq_epi8(chunk, _mm_set1_epi8(b'\r' as i8));
                        let colon_mask = _mm_cmpeq_epi8(chunk, _mm_set1_epi8(b':' as i8));
                        let comma_mask = _mm_cmpeq_epi8(chunk, _mm_set1_epi8(b',' as i8));
                        let lbrack_mask = _mm_cmpeq_epi8(chunk, _mm_set1_epi8(b'[' as i8));
                        let rbrack_mask = _mm_cmpeq_epi8(chunk, _mm_set1_epi8(b']' as i8));
                        let lbrace_mask = _mm_cmpeq_epi8(chunk, _mm_set1_epi8(b'{' as i8));
                        let rbrace_mask = _mm_cmpeq_epi8(chunk, _mm_set1_epi8(b'}' as i8));
                        let hash_mask = _mm_cmpeq_epi8(chunk, _mm_set1_epi8(b'#' as i8));
                        let amp_mask = _mm_cmpeq_epi8(chunk, _mm_set1_epi8(b'&' as i8));
                        let star_mask = _mm_cmpeq_epi8(chunk, _mm_set1_epi8(b'*' as i8));
                        let bang_mask = _mm_cmpeq_epi8(chunk, _mm_set1_epi8(b'!' as i8));
                        let pipe_mask = _mm_cmpeq_epi8(chunk, _mm_set1_epi8(b'|' as i8));
                        let gt_mask = _mm_cmpeq_epi8(chunk, _mm_set1_epi8(b'>' as i8));
                        let sq_mask = _mm_cmpeq_epi8(chunk, _mm_set1_epi8(b'\'' as i8));
                        let dq_mask = _mm_cmpeq_epi8(chunk, _mm_set1_epi8(b'"' as i8));
                        
                        let combined = _mm_or_si128(space_mask, _mm_or_si128(tab_mask, _mm_or_si128(nl_mask, _mm_or_si128(cr_mask, 
                            _mm_or_si128(colon_mask, _mm_or_si128(comma_mask, _mm_or_si128(lbrack_mask,
                            _mm_or_si128(rbrack_mask, _mm_or_si128(lbrace_mask, _mm_or_si128(rbrace_mask,
                            _mm_or_si128(hash_mask, _mm_or_si128(amp_mask, _mm_or_si128(star_mask,
                            _mm_or_si128(bang_mask, _mm_or_si128(pipe_mask, _mm_or_si128(gt_mask,
                            _mm_or_si128(sq_mask, dq_mask)))))))))))))))));
                        
                        let mask = _mm_movemask_epi8(combined);
                        
                        if mask != 0 {
                            let first_term = mask.trailing_zeros() as usize;
                            if first_term > 0 {
                                core::ptr::copy_nonoverlapping(p, out.data.as_mut_ptr().add(out.len), first_term);
                                out.len += first_term;
                            }
                            pos += first_term;
                            return Some((crate::BoundedString::<N>::from_str(out.as_str()), &buf[pos..]));
                        } else {
                            // No termination in this chunk, copy all 16 bytes
                            core::ptr::copy_nonoverlapping(p, out.data.as_mut_ptr().add(out.len), 16);
                            out.len += 16;
                            pos += 16;
                            p = p.add(16);
                        }
                    }
                }
            }
        }
        
        // Scalar fallback
        while pos < len {
            let b = unsafe { *ptr.add(pos) };
            if YAML_PLAIN_TERM_TABLE[b as usize] { break; }
            out.push_byte(b).ok()?;
            pos += 1;
        }
        
        if out.len == 0 { return None; }
        Some((crate::BoundedString::<N>::from_str(out.as_str()), &buf[pos..]))
    }
}

/// Optimized YAML scalar parser (handles quoted and plain scalars)
pub fn yaml_scalar_opt<const N: usize>() -> impl Fn(&[u8]) -> Option<(crate::BoundedString<N>, &[u8])> {
    move |buf| {
        let buf = skip_whitespace(buf);
        if buf.is_empty() { return None; }
        
        match buf[0] {
            b'\'' => {
                // Single-quoted string - use optimized parser
                let mut buf = &buf[1..];
                let mut out = StringParseBuffer::<N>::new();
                
                while let Some(&b) = buf.first() {
                    if b == b'\'' {
                        buf = &buf[1..];
                        if let Some(&b'\'') = buf.first() {
                            out.push_byte(b'\'').ok()?;
                            buf = &buf[1..];
                        } else {
                            return Some((crate::BoundedString::<N>::from_str(out.as_str()), buf));
                        }
                    } else if b == b'\n' {
                        out.push_byte(b'\n').ok()?;
                        buf = &buf[1..];
                    } else {
                        out.push_byte(b).ok()?;
                        buf = &buf[1..];
                    }
                }
                None
            }
            b'"' => {
                // Double-quoted string - use optimized escaped string parser
                escaped_string_opt::<N>(b'"')(buf)
            }
            b'|' | b'>' => {
                // Block scalars - simplified fast path
                let is_literal = buf[0] == b'|';
                let mut buf = &buf[1..];
                
                // Skip chomping indicator and indentation
                while let Some(&b) = buf.first() {
                    if b == b'+' || b == b'-' || (b >= b'0' && b <= b'9') || b == b' ' || b == b'\t' {
                        buf = &buf[1..];
                    } else { break; }
                }
                
                if buf.first() != Some(&b'\n') { return None; }
                buf = &buf[1..];
                
                let mut out = StringParseBuffer::<N>::new();
                while let Some(&b) = buf.first() {
                    if b == b'\n' {
                        if is_literal {
                            out.push_byte(b'\n').ok()?;
                        } else {
                            let next = buf.get(1);
                            if next == Some(&b'\n') {
                                out.push_byte(b'\n').ok()?;
                                out.push_byte(b'\n').ok()?;
                                buf = &buf[2..];
                                continue;
                            } else {
                                out.push_byte(b' ').ok()?;
                            }
                        }
                        buf = &buf[1..];
                    } else {
                        out.push_byte(b).ok()?;
                        buf = &buf[1..];
                    }
                }
                Some((crate::BoundedString::<N>::from_str(out.as_str()), buf))
            }
            _ => {
                // Plain scalar - use optimized parser
                yaml_plain_scalar_opt::<N>()(buf)
            }
        }
    }
}

/// Optimized YAML scalar with single-quoted fast path (for benchmarks)
pub fn yaml_scalar_fast<const N: usize>() -> impl Fn(&[u8]) -> Option<(crate::BoundedString<N>, &[u8])> {
    yaml_scalar_opt::<N>()
}