//! # vahi-buf
//!
//! Bounded buffers and parsing primitives for safe untrusted-input handling.
//!
//! ## Purpose
//!
//! Eliminates entire classes of bugs caused by unbounded iteration over
//! untrusted data:
//!
//! - **Filesystem parsers**: length-prefixed structures, directory entries
//! - **Driver queues**: bounded queue depths, completion ring handling
//! - **Network packets**: Malformed packet parsing, DoS via oversized structures
//! - **Any parser**: JSON, CBOR, protobuf, custom binary formats
//!
//! ## Design Principles
//!
//! - **`no_std` compatible** — works in kernels, embedded, WASM
//! - **Zero mandatory dependencies** — `alloc` optional for `Vec`/`String` helpers
//! - **Explicit bounds** — every operation requires a declared maximum
//! - **Fail-closed** — on bound violation, return `Error::BoundExceeded`; never panic
//! - **Composable** — `BoundedReader`, `BoundedIter`, `BoundedVec`, `BoundedString` work together
//!
//! ## Quick Start
//!
//! ```rust
//! use vahi_buf::{BoundedReader, BoundedVec, BoundedString, ReadExactExt};
//!
//! // Parse a length-prefixed array with hard bound
//! let data = b"\x05\x00\x00\x00hello"; // u32 len=5 + 5 bytes
//! let mut reader = BoundedReader::new(data, 1024);
//! let len = reader.read_u32_le()?;
//! let mut buf = [0u8; 256];
//! let n = reader.read_exact_bounded(&mut buf[..len as usize])?;
//! assert_eq!(&buf[..n], b"hello");
//!
//! // Bounded vector (compile-time capacity)
//! let mut vec = BoundedVec::<u32, 8>::new();
//! vec.try_push(42).unwrap();
//!
//! // Bounded string
//! let mut s = BoundedString::<64>::new();
//! s.try_push_str("hello").unwrap();
//! # Ok::<(), vahi_buf::Error>(())
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![deny(missing_docs, clippy::undocumented_unsafe_blocks)]
#![allow(unsafe_code)] // Required for BoundedVec and fixed_size_parser

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "bitreader")]
mod bitreader;
#[cfg(feature = "checksums")]
mod checksum;
mod error;
mod iter;
pub mod combinator_optimized;
#[cfg(feature = "proptest-support")]
mod proptest;

#[cfg(feature = "kani")]
mod kani;
mod read_exact;
mod reader;
mod vec;

#[cfg(feature = "checksums")]
pub use checksum::ChecksumExt;
pub use error::{Error, ErrorPos, IntoBoundedError, Result};
pub use iter::{combinator, fixed_size_parser, len_prefixed_parser, BoundedIter, BoundedIterExt, IterState, FixedSizeParseable};
pub use iter::combinator::{
    // Core combinators
    escaped_string, raw_string, skip_ws, skip_ws_and_comments,
    identifier, number_string,
    // JSON
    json_string, json_number, json_bool_or_null, json_value, parse_json,
    JsonValue,
    // HTTP
    http_request_line, http_status_line, http_header, http_headers, http_request, http_response, http_chunked,
    // TOML
    toml_bare_key, toml_dotted_key, toml_key, toml_value, toml_array_parser, toml_inline_table_parser,
    toml_number_or_datetime, toml_table_header, parse_toml,
    TomlValue,
    // YAML
    yaml_scalar, yaml_sequence, yaml_mapping, yaml_value, yaml_tag, yaml_anchor, yaml_alias,
    parse_yaml,
    YamlValue,
};

pub use combinator_optimized::{
    // Optimized core combinators
    skip_whitespace, skip_whitespace_and_comments, escaped_string_opt, number_string_opt, identifier_opt,
    // Primitive parsers (zero allocation)
    take, tag_byte, tag, tag_opt, tag_fast, byte, le_u8, le_u16, le_u32, le_u64,
    be_u16, be_u32, be_u64, leb128_u64,
    // Combinators (no_std compatible)
    map, and_then, or, many_array, length_prefixed_array,
    // JSON optimized (arena-based)
    json_string_opt, json_number_opt, json_atom_opt, parse_json_arena,
    JsonValueArena, JsonAtom,
    // Arena allocator
    ParseArena,
    // Lookup tables
    WHITESPACE_TABLE, ESCAPE_TABLE, HEX_VAL_TABLE, NUMBER_START_TABLE,
    IDENT_START_TABLE, IDENT_CONT_TABLE,
};

#[cfg(feature = "alloc")]
pub use combinator_optimized::{
    // Combinators (requires alloc for BoundedVecDyn)
    many, length_prefixed,
};

#[cfg(feature = "alloc")]
pub use iter::combinator::{
    // Core combinators (alloc)
    escaped_string_dyn,
    // JSON (alloc)
    json_string_dyn, parse_json_dyn,
    JsonValueDyn,
    // TOML (alloc)
    TomlValueDyn,
    // YAML (alloc)
    YamlValueDyn,
};

#[cfg(feature = "alloc")]
pub use combinator_optimized::{
    JsonValueDynOpt, parse_json_dyn_opt,
};
pub use read_exact::ReadExactExt;
pub use reader::{BoundedReader, BoundedReaderExt, Mark};
#[cfg(feature = "alloc")]
pub use vec::{BoundedStringDyn, BoundedVecDyn};
pub use vec::{BoundedString, BoundedVec, BoundedVecExt};

#[cfg(feature = "bitreader")]
pub use bitreader::BitReader;

#[cfg(feature = "checksums")]
pub use checksum::{crc32_combine, crc32c_combine, crc64_ecma_combine, Adler32, Crc32, Crc32c, Crc64};

/// Maximum reasonable default bounds for common structures.
///
/// These are generous defaults; tighten per use-case.
pub mod limits {
    /// Default maximum items for bounded iteration (generous default; tighten per use-case)
    pub const MAX_ITEMS_DEFAULT: usize = 4096;

    /// Maximum extents/segments in a single structure
    pub const MAX_EXTENT_COUNT: usize = 1024;

    /// Maximum queue depth for bounded queues
    pub const MAX_QUEUE_DEPTH: usize = 65536;

    /// Max packet size for network parsing (Jumbo frames + headers)
    pub const MAX_PACKET_SIZE: usize = 9216;

    /// Max total allocation for a single parsed structure
    pub const MAX_STRUCT_SIZE: usize = 1_048_576; // 1 MiB

    /// Max path component length
    pub const MAX_PATH_COMPONENT: usize = 255;

    /// Max symlink target length
    pub const MAX_SYMLINK_TARGET: usize = 4096;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_reader_basic() {
        let data = b"hello world";
        let mut r = BoundedReader::new(data, 100);
        assert_eq!(r.read_u8().unwrap(), b'h');
        assert_eq!(r.read_u16_le().unwrap(), u16::from_le_bytes(*b"el"));
        assert_eq!(r.remaining(), 8);
    }

    #[test]
    fn bounded_reader_exceeds_bound() {
        let data = b"hi";
        let mut r = BoundedReader::new(data, 1);
        assert!(r.read_u8().is_ok());
        assert!(matches!(r.read_u8(), Err(Error::BoundExceeded)));
    }

    #[test]
    fn bounded_iter_basic() {
        let data = [1u8, 2, 3, 4, 5];
        let mut iter = BoundedIter::new(&data, 10, |buf| {
            if buf.is_empty() {
                return None;
            }
            Some((buf[0], &buf[1..]))
        });
        let mut sum = 0;
        while let Some(v) = iter.next().unwrap() {
            sum += v;
        }
        assert_eq!(sum, 15);
    }

    #[test]
    fn bounded_iter_respects_limit() {
        let data = [0u8; 100];
        let mut iter = BoundedIter::new(&data, 5, |buf| Some((buf[0], &buf[1..])));
        let mut count = 0;
        while iter.next().unwrap().is_some() {
            count += 1;
        }
        assert_eq!(count, 5);
    }

    #[test]
    fn bounded_vec_push_respects_capacity() {
        let mut v = BoundedVec::<u32, 3>::new();
        assert!(v.try_push(1).is_ok());
        assert!(v.try_push(2).is_ok());
        assert!(v.try_push(3).is_ok());
        assert!(matches!(v.try_push(4), Err(Error::BoundExceeded)));
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn bounded_vec_from_iter() {
        use alloc::vec::Vec;
        let data: Vec<u8> = (0..10).collect();
        let v = BoundedVecDyn::from_iter_bounded(data.into_iter(), 5);
        assert_eq!(v.len(), 5);
        assert_eq!(v.as_slice(), &[0, 1, 2, 3, 4]);
    }

    #[test]
    fn read_exact_bounded() {
        use read_exact::ReadExactExt;
        let data = b"hello";
        let mut r = BoundedReader::new(data, 10);
        let mut buf = [0u8; 10];
        let n = r.read_exact_bounded(&mut buf[..3]).unwrap();
        assert_eq!(n, 3);
        assert_eq!(&buf[..3], b"hel");
    }

    #[test]
    fn read_exact_bounded_truncates() {
        use read_exact::ReadExactExt;
        let data = b"hi";
        let mut r = BoundedReader::new(data, 10);
        let mut buf = [0u8; 10];
        let n = r.read_exact_bounded(&mut buf[..5]).unwrap();
        assert_eq!(n, 2);
        assert_eq!(&buf[..2], b"hi");
    }

    #[test]
    fn iter_state_tracks_progress() {
        let data = [1, 2, 3];
        let mut iter = BoundedIter::new(&data, 10, |buf| Some((buf[0], &buf[1..])));
        assert_eq!(iter.state().consumed, 0);
        iter.next().unwrap();
        assert_eq!(iter.state().consumed, 1);
        iter.next().unwrap();
        assert_eq!(iter.state().consumed, 2);
    }
}
