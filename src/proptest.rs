//! Property-based testing strategies for vahi-buf types.
//!
//! This module provides `proptest` strategies for generating valid test inputs
//! for `BoundedReader`, `BoundedIter`, `BoundedVec`, and related types.
//!
//! Enable with the `proptest-support` feature (enabled by default in tests).

#![cfg(feature = "proptest-support")]
#![cfg_attr(not(feature = "std"), no_std)]
#![allow(dead_code)] // Strategies are public API for external use

#[cfg(feature = "alloc")]
extern crate alloc;

use proptest::strategy::Strategy;

/// Strategy for generating valid byte slices with bounds.
pub fn byte_slice_strategy(max_len: usize) -> impl Strategy<Value = Vec<u8>> {
    proptest::collection::vec(0u8..=255, 0..=max_len)
}

/// Strategy for generating valid `BoundedReader` instances.
pub fn bounded_reader_strategy(
    max_buf_len: usize,
    max_limit: usize,
) -> impl Strategy<Value = (Vec<u8>, usize)> {
    (byte_slice_strategy(max_buf_len), 1usize..=max_limit)
        .prop_map(move |(buf, limit)| (buf, limit.min(max_buf_len)))
}

/// Strategy for generating valid `BoundedVec` contents.
#[cfg(feature = "alloc")]
pub fn bounded_vec_strategy<T>(max_cap: usize) -> impl Strategy<Value = crate::BoundedVecDyn<T>>
where
    T: proptest::arbitrary::Arbitrary + Clone + 'static,
    T::Strategy: 'static,
{
    proptest::collection::vec(T::arbitrary(), 0..=max_cap)
        .prop_map(move |vec| crate::BoundedVecDyn::from_vec(vec, max_cap))
}

/// Strategy for generating valid `BoundedVec` contents with fixed capacity.
pub fn bounded_vec_fixed_strategy<T, const N: usize>(
) -> impl Strategy<Value = crate::BoundedVec<T, N>>
where
    T: proptest::arbitrary::Arbitrary + Clone + Copy + 'static,
    T::Strategy: 'static,
{
    proptest::collection::vec(T::arbitrary(), 0..=N)
        .prop_map(|vec| crate::BoundedVec::from_slice(&vec))
}

/// Strategy for generating valid length-prefixed data.
pub fn length_prefixed_strategy(
    max_len: usize,
    max_payload: usize,
) -> impl Strategy<Value = Vec<u8>> {
    (
        0usize..=max_payload.min(max_len),
        byte_slice_strategy(max_payload),
    )
        .prop_map(|(len, mut payload)| {
            payload.truncate(len);
            let mut buf = (len as u32).to_le_bytes().to_vec();
            buf.extend(payload);
            buf
        })
}

/// Strategy for generating valid Pascal-style strings (u8 length + UTF-8).
pub fn pascal_string_strategy(max_len: usize) -> impl Strategy<Value = Vec<u8>> {
    (
        0u8..=max_len as u8,
        proptest::collection::vec(0x20u8..=0x7E, 0..=max_len),
    )
        .prop_map(|(len, mut payload)| {
            let mut buf = vec![len];
            payload.truncate(len as usize);
            buf.extend(payload);
            buf
        })
}

/// Strategy for generating valid C strings (null-terminated).
pub fn cstr_strategy(max_len: usize) -> impl Strategy<Value = Vec<u8>> {
    proptest::collection::vec(0x20u8..=0x7E, 0..=max_len.saturating_sub(1)).prop_map(
        |mut payload| {
            payload.push(0);
            payload
        },
    )
}

/// Property test: BoundedReader round-trip with length-prefixed data.
#[cfg(test)]
mod proptest_tests {
    use super::*;
    use crate::{BoundedReader, ReadExactExt};
    use proptest::prop_assert;
    use proptest::prop_assert_eq;

    proptest::proptest! {
        #[test]
        fn test_length_prefixed_roundtrip(
            len in 0u32..=1000,
            payload in proptest::collection::vec(0u8..=255, 0..=1000),
        ) {
            let len = len as usize;
            let mut payload = payload.into_iter().take(len).collect::<Vec<_>>();
            // Ensure payload has at least len bytes by padding
            payload.resize(len, 0);

            let mut buf = (len as u32).to_le_bytes().to_vec();
            buf.extend(payload.clone());

            let mut reader = BoundedReader::new(&buf, buf.len() + 10);
            let read_len = reader.read_u32_le().unwrap() as usize;
            prop_assert_eq!(read_len, len);

            let mut buf_out = vec![0u8; len];
            let n = reader.read_exact_bounded(&mut buf_out).unwrap();
            prop_assert_eq!(n, len);
            prop_assert_eq!(buf_out, payload);
        }

        #[test]
        fn test_bounded_reader_bounds_enforced(
            buf in byte_slice_strategy(100),
            limit in 1usize..=200,
        ) {
            let limit = limit.min(buf.len() + 50);
            let mut reader = BoundedReader::new(&buf, limit);

            // Should be able to read up to min(buf.len(), limit) bytes
            let max_readable = buf.len().min(limit);
            let mut buf_out = vec![0u8; max_readable];
            let n = reader.read(&mut buf_out).unwrap();
            prop_assert_eq!(n, max_readable);

            // Next read should hit bound
            let mut extra = [0u8; 1];
            prop_assert!(reader.read(&mut extra).is_err() || reader.read(&mut extra).unwrap() == 0);
        }

        #[test]
        fn test_sub_reader_inherits_bounds(
            buf in byte_slice_strategy(100),
            outer_limit in 10usize..=100,
            inner_limit in 1usize..=50,
        ) {
            let outer = outer_limit.min(buf.len());
            // Inner limit must not exceed outer limit for the test to make sense
            let inner = inner_limit.min(outer);

            // Skip if buffer is empty (no bytes to read)
            if buf.is_empty() {
                return Ok(());
            }

            let mut reader = BoundedReader::new(&buf, outer);
            let mut sub = match reader.with_limit(inner) {
                Ok(s) => s,
                Err(_) => {
                    // If inner > available, skip this test case
                    prop_assert!(inner > buf.len());
                    return Ok(());
                }
            };

            // Sub-reader should be limited to inner
            let max_readable = buf.len().min(inner);
            let mut buf_out = vec![0u8; max_readable];
            let n = sub.read(&mut buf_out).unwrap();
            prop_assert_eq!(n, max_readable);

            // Parent should be unchanged
            prop_assert_eq!(reader.consumed(), 0);
        }
    }
}
