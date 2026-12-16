# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0-beta.2] - 2026-12-15

### Added
- **SIMD-accelerated whitespace skipping** (`skip_whitespace`) with SSE2 (16-byte) and AVX2 (32-byte) paths, automatic fallback to 8-byte unrolled scalar
- **Arena allocator** (`ParseArena`) with compile-time alignment hints (`alloc_aligned::<T, const ALIGN: usize>()`) for zero-cost recursive parsing
- **Pre-computed 256-entry lookup tables** for all character classifications: whitespace, escapes, hex digits, number starts, identifiers, ASCII digits/hex, JSON structural chars, newline detection
- **Bulk `copy_nonoverlapping` in `escaped_string_opt`** - avoids per-byte pushes in SIMD fast path
- **Fused JSON structural dispatch** via `JSON_STRUCT_TABLE` (O(1) branch)
- **Branchless 32-bit atom matching** for "true"/"false"/"null" (single `u32` load + compare)
- **64/128/256-bit tag comparisons** in `tag_fast` for 1-32 byte tags
- **Unrolled LEB128 and endian parsers** - explicit byte loads, no loops
- **Optimized YAML scalar parser** - SIMD plain scalar parsing + `YAML_PLAIN_TERM_TABLE` + optimized quote handling
- **New benchmarks**: 5 benchmark suites (core, http, json, toml, yaml) with comparisons against popular crates
- **Working examples**: `parse_json`, `parse_http`, `parse_toml`, `parse_yaml`

### Changed
- **Version bump** to 0.1.0-beta.2
- **Removed redundant benchmark examples** (`bench_comparison.rs`, `bench_io.rs`, `bench_vs_fastest.rs`)
- **Updated Cargo.toml** with bench harness configuration
- **Updated README.md** with optimized module documentation

### Performance Improvements
| Component | Improvement |
|-----------|-------------|
| `take/5` | **~2.6 GiB/s** (4.5% faster) |
| `tag_fast/11` | **~6.3 GiB/s** (6.6% faster) |
| `byte/ascii_digit` | **~570 MiB/s** (15% faster) |
| `le_u16` | **~1.37 GiB/s** (19.5% faster) |
| `be_u16` | **~1.33 GiB/s** (62.8% faster) |
| `le_u32` | **~2.88 GiB/s** (12% faster) |
| `leb128/10B` | **~1.10 GiB/s** (12.5% faster) |
| `lookup/hex_val` | **~624 ps** (21% faster) |
| `lookup/number_start` | **~838 ps** (16% faster) |
| `lookup/ident_start` | **~812 ps** (10% faster) |

### YAML Scalar Parsing (Major Improvements)
| Scalar Type | Before | After | Speedup |
|-------------|--------|-------|---------|
| string | 80-85 ns | **40-44 ns** | **~50% faster** |
| integer | 24-25 ns | **17-18 ns** | **~30% faster** |
| float | 34-37 ns | **23-24 ns** | **~32% faster** |
| bool | 34-35 ns | **23-24 ns** | **~30% faster** |
| null | 24-25 ns | **17-18 ns** | **~30% faster** |

### TOML Parsing (vs `toml` crate)
| Benchmark | vahi-buf | toml crate |
|-----------|----------|------------|
| Simple parse | 2.3 µs | 1.7 µs |
| **Complex parse** | **~7.4 µs** | **~9.4 µs** (vahi **21% faster**) |

### Fixed
- Removed redundant benchmark example files
- Cleaned up build artifacts (~700 MB removed)

### Testing
- All **69 tests** pass with `--features alloc` (std mode)
- All **47 tests** pass without alloc (`no_std` mode)
- **Kani formal verification** preserved and compiles
- All **4 examples** work correctly

## [0.1.0-beta.1] - 2026-12-14

### Added
- Initial release of vahi-buf
- Bounded buffers: `BoundedVec<T, N>`, `BoundedString<N>`, `BoundedReader`, `BoundedIter`
- Parser combinators for JSON, HTTP, TOML, YAML
- Parser combinator framework: `take`, `tag`, `map`, `and_then`, `or`, `many`, `length_prefixed`
- Fixed-size fast path: `next_fixed_size()`, `read_u32_le_many()`
- LEB128/varint parsing with bounds
- Checksums (CRC32, CRC64) with `checksums` feature
- Bit reader for protocol parsing
- `no_std` + `alloc` support
- Property-based testing with proptest
- Kani formal verification harnesses
- Fuzz targets for AFL/honggfuzz
- Comprehensive test suite (116 tests)