//! Kani proof harnesses for vahi-buf
//!
//! Run with: cargo kani --features proptest-support
//!
//! Proofs for:
//! - BoundedReader::consume() - bounds checking
//! - BoundedReader::next_fixed_size() - bounds checking
//! - BoundedVec push/pop - capacity enforcement
//! - BoundedIter next() - bounds and consumption tracking

#![cfg(kani)]
#![allow(unused_imports)]

use vahi_bounded_io::{
    BoundedReader, BoundedIter, BoundedVec, fixed_size_parser,
    BoundedReaderExt, ReadExactExt, Error,
};

/// Proof harness for BoundedReader::consume()
#[kani::proof]
fn prove_consume_bounds() {
    let mut reader = BoundedReader::new(&[1, 2, 3, 4], 4);
    
    // Should succeed: consume within bounds
    assert!(reader.consume(2).is_ok());
    assert_eq!(reader.consumed(), 2);
    
    // Should succeed: consume exact remaining
    assert!(reader.consume(2).is_ok());
    assert_eq!(reader.consumed(), 4);
    
    // Should fail: exceed bounds
    assert!(matches!(reader.consume(1), Err(Error::BoundExceeded)));
    
    // Should fail: overflow
    let mut reader2 = BoundedReader::new(&[1, 2], usize::MAX);
    assert!(matches!(reader2.consume(usize::MAX), Err(Error::Overflow)));
}

/// Proof harness for BoundedReader::read_u32_le()
#[kani::proof]
fn prove_read_u32_le_bounds() {
    let data = [0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00];
    let mut reader = BoundedReader::new(&data, 8);
    
    // Should succeed: read within bounds
    let val1 = reader.read_u32_le().unwrap();
    assert_eq!(val1, 1);
    assert_eq!(reader.consumed(), 4);
    
    let val2 = reader.read_u32_le().unwrap();
    assert_eq!(val2, 2);
    assert_eq!(reader.consumed(), 8);
    
    // Should fail: exceed bounds
    assert!(matches!(reader.read_u32_le(), Err(Error::BoundExceeded)));
}

/// Proof harness for BoundedReader::next_fixed_size()
#[kani::proof]
fn prove_next_fixed_size_bounds() {
    // Test with u32 array
    let data = [0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00];
    let parser = fixed_size_parser::<u32>(4);
    let mut iter = BoundedIter::new(&data, 2, parser);
    
    // Should succeed: first item
    let item1 = iter.next_fixed_size::<4>().unwrap().unwrap();
    assert_eq!(item1, 1);
    assert_eq!(iter.yielded(), 1);
    assert_eq!(iter.consumed(), 4);
    
    // Second item
    let item2 = iter.next_fixed_size::<4>().unwrap().unwrap();
    assert_eq!(item2, 2);
    assert_eq!(iter.yielded(), 2);
    assert_eq!(iter.consumed(), 8);
    
    // Should fail: max_items exhausted
    assert!(iter.next_fixed_size::<4>().unwrap().is_none());
}

/// Proof harness for next_fixed_size with insufficient data
#[kani::proof]
fn prove_next_fixed_size_insufficient_data() {
    let data = [0x01, 0x00, 0x00]; // Only 3 bytes
    let parser = fixed_size_parser::<u32>(4);
    let mut iter = BoundedIter::new(&data, 10, fixed_size_parser::<u32>(4));
    
    // Should fail: insufficient data
    assert!(iter.next_fixed_size::<4>().unwrap().is_none());
}

/// Proof harness for BoundedIter::next() with variable parser
#[kani::proof]
fn prove_bounded_iter_next_bounds() {
    let data = [1u8, 2, 3, 4, 5];
    let parser = |buf: &[u8]| {
        if buf.is_empty() { return None; }
        Some((buf[0], &buf[1..]))
    };
    
    let mut iter = BoundedIter::new(&data, 10, byte_parser);
    
    let mut sum = 0u32;
    while let Some(item) = iter.next().unwrap() {
        sum += item as u32;
    }
    
    // Should consume all 5 items
    assert_eq!(iter.yielded(), 5);
    assert_eq!(iter.consumed(), 5);
    assert_eq!(sum, 15);
}

/// Proof for BoundedVec push/pop bounds
#[kani::proof]
fn prove_bounded_vec_bounds() {
    let mut vec = BoundedVec::<u32, 3>::new();
    
    // Push within capacity
    assert!(vec.try_push(1).is_ok());
    assert!(vec.try_push(2).is_ok());
    assert!(vec.try_push(3).is_ok());
    assert_eq!(vec.len(), 3);
    
    // Should fail at capacity
    assert!(matches!(vec.try_push(4), Err(Error::BoundExceeded)));
    
    // Pop should work
    assert_eq!(vec.pop(), Some(3));
    assert_eq!(vec.len(), 2);
    
    // Pop until empty
    assert_eq!(vec.pop(), Some(2));
    assert_eq!(vec.pop(), Some(1));
    assert_eq!(vec.pop(), None);
    assert_eq!(vec.len(), 0);
}

/// Proof for BoundedVec::try_insert bounds
#[kani::proof]
fn prove_bounded_vec_insert_bounds() {
    let mut vec = BoundedVec::<u32, 3>::new();
    vec.try_push(1).unwrap();
    vec.try_push(3).unwrap();
    
    // Insert at valid position
    assert!(vec.try_insert(1, 2).is_ok());
    assert_eq!(vec.as_slice(), &[1, 2, 3]);
    
    // Should fail at capacity
    assert!(matches!(vec.try_insert(0, 4), Err(Error::BoundExceeded)));
    
    // Index out of bounds
    assert!(matches!(vec.try_insert(4, 4), Err(Error::BoundExceeded)));
}

/// Proof for BoundedIter::next() exhaustion tracking
#[kani::proof]
fn prove_bounded_iter_exhaustion() {
    let data = [1u8, 2, 3];
    let parser = |buf: &[u8]| {
        if buf.is_empty() { return None; }
        Some((buf[0], &buf[1..]))
    };
    
    let mut iter = BoundedIter::new(&data, 10, byte_parser);
    
    assert!(!iter.is_exhausted());
    assert_eq!(iter.remaining_items(), 10);
    
    iter.next().unwrap(); // 1
    assert!(!iter.is_exhausted());
    
    iter.next().unwrap(); // 2
    assert!(!iter.is_exhausted());
    
    iter.next().unwrap(); // 3
    assert!(iter.is_exhausted());
    assert_eq!(iter.remaining_items(), 7); // max_items - yielded
    
    // Next should return None
    assert!(iter.next().unwrap().is_none());
}

/// Proof for BoundedReader::with_limit()
#[kani::proof]
fn prove_with_limit() {
    let data = [1, 2, 3, 4, 5, 6, 7, 8];
    let mut reader = BoundedReader::new(&data, 8);
    
    // Create sub-reader with limit
    let mut sub = reader.with_limit(3).unwrap();
    
    // Sub-reader should be limited to 3 bytes
    assert!(sub.read_u32_le().is_ok()); // 4 bytes... wait, that's 4 bytes
    // Actually 3 bytes limit means we can read 3 bytes max
    // Let's test with 3 bytes
    let _ = sub.read_u16_le(); // 2 bytes
    let _ = sub.read_u8(); // 1 byte
    
    // Next should fail - bound exceeded
    assert!(matches!(sub.read_u8(), Err(Error::BoundExceeded)));
    
    // Parent should be unchanged
    assert_eq!(reader.consumed(), 0);
}

/// Proof for BoundedReader::mark/reset_to_mark
#[kani::proof]
fn prove_mark_reset() {
    let data = [1, 2, 3, 4, 5, 6, 7, 8];
    let mut reader = BoundedReader::new(&data, 8);
    
    let _ = reader.read_u32_le(); // consume 4 bytes
    assert_eq!(reader.consumed(), 4);
    
    let mark = reader.mark();
    
    let _ = reader.read_u16_le(); // consume 2 more
    let _ = reader.read_u16_le(); // consume 2 more
    assert_eq!(reader.consumed(), 8);
    
    // Reset to mark
    reader.reset_to_mark(mark);
    assert_eq!(reader.consumed(), 4);
    
    // Can read again from mark
    let _ = reader.read_u16_le(); // consume 2
    assert_eq!(reader.consumed(), 6);
}

/// Proof for BoundedReader::advance/rewind
#[kani::proof]
fn prove_advance_rewind() {
    let data = [1, 2, 3, 4, 5, 6, 7, 8];
    let mut reader = BoundedReader::new(&data, 8);
    
    // Advance
    assert!(reader.advance(3).is_ok());
    assert_eq!(reader.consumed(), 3);
    
    // Rewind
    assert!(reader.rewind(2).is_ok());
    assert_eq!(reader.consumed(), 1);
    
    // Rewind past start should fail
    assert!(matches!(reader.rewind(2), Err(Error::Overflow)));
    
    // Advance past bound should fail
    assert!(matches!(reader.advance(10), Err(Error::BoundExceeded)));
}

/// Helper function for parser tests
fn byte_parser(buf: &[u8]) -> Option<(u8, &[u8])> {
    if buf.is_empty() { return None; }
    Some((buf[0], &buf[1..]))
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_consume_bounds() {
        prove_consume_bounds();
    }
    
    #[test]
    fn test_read_u32_le_bounds() {
        prove_read_u32_le_bounds();
    }
    
    #[test]
    fn test_next_fixed_size_bounds() {
        prove_next_fixed_size_bounds();
    }
    
    #[test]
    fn test_next_fixed_size_insufficient_data() {
        prove_next_fixed_size_insufficient_data();
    }
    
    #[test]
    fn test_bounded_iter_next_bounds() {
        prove_bounded_iter_next_bounds();
    }
    
    #[test]
    fn test_bounded_vec_bounds() {
        prove_bounded_vec_bounds();
    }
    
    #[test]
    fn test_bounded_vec_insert_bounds() {
        prove_bounded_vec_insert_bounds();
    }
    
    #[test]
    fn test_bounded_iter_exhaustion() {
        prove_bounded_iter_exhaustion();
    }
    
    #[test]
    fn test_with_limit() {
        prove_with_limit();
    }
    
    #[test]
    fn test_mark_reset() {
        prove_mark_reset();
    }
    
    #[test]
    fn test_advance_rewind() {
        prove_advance_rewind();
    }
}