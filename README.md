# vahi-buf

[![Crates.io](https://img.shields.io/crates/v/vahi-buf.svg)](https://crates.io/crates/vahi-buf)
[![Documentation](https://docs.rs/vahi-buf/badge.svg)](https://docs.rs/vahi-buf)
[![License](https://img.shields.io/crates/l/vahi-buf.svg)](https://github.com/skyious/vahi-buf/blob/main/LICENSE.md)

Bounded buffers and parsing primitives for safe untrusted-input handling in `no_std` and `std` contexts.

## Purpose

Eliminates entire classes of bugs caused by unbounded iteration over untrusted data:

- **Filesystem parsers**: length-prefixed structures, directory entries
- **Driver queues**: bounded queue depths, completion ring handling
- **Network packets**: Malformed packet parsing, DoS via oversized structures
- **Any parser**: JSON, CBOR, protobuf, custom binary formats

## Features

- **`no_std` compatible** — works in kernels, embedded, WASM
- **Zero mandatory dependencies** — `alloc` optional for `Vec`/`String` helpers
- **Explicit bounds** — every operation requires a declared maximum
- **Fail-closed** — on bound violation, return `Error::BoundExceeded`; never panic
- **Composable** — `BoundedReader`, `BoundedIter`, `BoundedVec`, `BoundedString` work together

## Quick Start

```toml
[dependencies]
vahi-buf = { version = "0.1", features = ["std"] }
```

> **Note**: The version badge above auto-updates from crates.io. For the latest version, check [crates.io/crates/vahi-buf](https://crates.io/crates/vahi-buf) or use `cargo search vahi-buf`.

```rust
use vahi_buf::{BoundedReader, BoundedIter, ReadExactExt, limits};

// Parse a length-prefixed array with hard bound
let data = b"\x05\x00\x00\x00hello"; // u32 len=5 + 5 bytes
let mut reader = BoundedReader::new(data, 1024);
let len = reader.read_u32_le()?;
let mut buf = [0u8; 256];
let n = reader.read_exact_bounded(&mut buf[..len as usize])?;
assert_eq!(&buf[..n], b"hello");

// Parse items with hard limit (prevents unbounded iteration bugs)
let mut iter = BoundedIter::new(data, limits::MAX_ITEMS_DEFAULT, |buf| {
    // parse one item, return (item, remaining_buf)
    parse_item(buf)
});
while let Some(entry) = iter.next()? {
    process(entry);
}
```

## Core Types

| Type | Description |
|------|-------------|
| `BoundedReader<'a>` | Byte reader with hard byte limit |
| `BoundedIter<'a, T, F>` | Iterator parsing items with hard item limit |
| `BoundedVec<T, const N: usize>` | Fixed-capacity vector (compile-time bound) |
| `BoundedVecDyn<T>` | Runtime-bounded vector (requires `alloc`) |
| `BoundedString<const N: usize>` | Fixed-capacity string (compile-time bound) |
| `BoundedStringDyn<T>` | Runtime-bounded string (requires `alloc`) |
| `ReadExactExt` | Extension trait for exact reads with bounds |
| `BitReader` | Bit-level parsing (requires `bitreader` feature) |
| `Crc32c` / `Crc32` / `Crc64` / `Adler32` | Streaming checksums (requires `checksums` feature) |
| `combinator` | Parser combinators (requires `alloc` for some) |

## Cargo Features

| Feature | Description |
|---------|-------------|
| `std` | Enable `std` support (enables `io::Read` impl) |
| `alloc` | Enable `alloc` support (enables `BoundedVecDyn`, `BoundedStringDyn`, `Vec` helpers) |
| `bitreader` | Enable `BitReader` for bit-level parsing |
| `checksums` | Enable CRC32C, CRC32, CRC64, Adler32 streaming checksums |
| `proptest-support` | Enable property-based testing strategies |
| `kani` | Enable Kani formal verification harnesses |
| `nightly` | Nightly-only features (reserved) |

Default: `std`

## License

Custom MIT (see [LICENSE.md](LICENSE.md))