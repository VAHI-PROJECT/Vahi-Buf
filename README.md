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
use vahi_buf::{BoundedReader, BoundedIter, ReadExactExt, limits, combinator::*};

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

// Parse JSON with bounded depth and size
let json = br#"{"users": [{"name": "Alice", "age": 30}, {"name": "Bob", "age": 25}]}"#;
let (value, _rest) = parse_json::<64, 16>(json, 8).expect("valid JSON");
assert!(matches!(value, JsonValue::Object(_)));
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
| `combinator` | Parser combinators for structured formats |

## Parser Combinators (in `combinator` module)

The `combinator` module provides bounded parser combinators for common structured formats. All combinators enforce explicit bounds (max depth, max items, max string length) and work in `no_std` + `alloc` contexts.

### Core Combinators
- `escaped_string<const N>()` / `escaped_string_dyn()` — JSON/TOML/YAML string escaping (`\n`, `\t`, `\uXXXX`, `\u{XXXXXX}`)
- `number_string<const N>()` / `number_string_dyn()` — Integers, floats, hex (`0x`), octal (`0o`), binary (`0b`), scientific notation
- `identifier<const N>()` — Alphanumeric + underscore identifiers
- `skip_ws()` / `skip_ws_and_comments()` — Whitespace and comment (`#`, `//`) skipping

### JSON (`json_*` / `parse_json` / `JsonValue<N, M>` / `JsonValueDyn`)
- `json_string()`, `json_number()`, `json_bool_or_null()` — Primitive parsers
- `json_value(max_depth)` — Recursive value parser with depth limit
- `parse_json(buf, max_depth)` — Top-level document parser
- `JsonValue<N, M>` — Bounded enum: `Null`, `Bool`, `Number`, `String`, `Array`, `Object`

### HTTP (`http_*`)
- `http_request_line()`, `http_status_line()` — Request/status line parsers
- `http_header()`, `http_headers(max_headers)` — Header parsers with folding support
- `http_request()`, `http_response()` — Full request/response parsers
- `http_chunked()` — Chunked transfer encoding parser

### TOML (`toml_*` / `parse_toml` / `TomlValue<N, M>` / `TomlValueDyn`)
- `toml_key()`, `toml_bare_key()`, `toml_dotted_key()` — Key parsers
- `toml_value()` — Value parser (strings, numbers, booleans, arrays, inline tables, datetimes)
- `toml_array()`, `toml_inline_table()` — Array and inline table parsers
- `toml_table_header()` — `[table]`, `[table.sub]`, `[[array]]` headers
- `parse_toml()` — Top-level document parser
- `TomlValue<N, M>` — Bounded enum: `String`, `Integer`, `Float`, `Bool`, `Datetime`, `Array`, `InlineTable`

### YAML (`yaml_*` / `parse_yaml` / `YamlValue<N, M>` / `YamlValueDyn`)
- `yaml_scalar()` — Plain, single-quoted, double-quoted, literal (`|`), folded (`>`) scalars
- `yaml_sequence()` — Block (`- item`) and flow (`[a, b]`) sequences
- `yaml_mapping()` — Block (`key: value`) and flow (`{k: v}`) mappings
- `yaml_tag()`, `yaml_anchor()`, `yaml_alias()` — Tag/anchor/alias parsers
- `parse_yaml()` — Top-level document parser (auto-detects block mappings)
- `YamlValue<N, M>` — Bounded enum: `Null`, `Bool`, `Integer`, `Float`, `String`, `Sequence`, `Mapping`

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