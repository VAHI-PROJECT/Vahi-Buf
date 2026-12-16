use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use vahi_buf::combinator_optimized::{
    skip_whitespace, take, tag_byte, tag, tag_fast, byte, 
    le_u8, le_u16, le_u32, le_u64, be_u16, be_u32, be_u64, leb128_u64,
    WHITESPACE_TABLE, ESCAPE_TABLE, HEX_VAL_TABLE, NUMBER_START_TABLE,
    IDENT_START_TABLE, IDENT_CONT_TABLE,
};

fn bench_take(c: &mut Criterion) {
    let mut group = c.benchmark_group("take");
    let input = b"hello world test data";
    
    for n in [1, 5, 10, 20] {
        group.throughput(Throughput::Bytes(n as u64));
        
        group.bench_with_input(BenchmarkId::new("vahi", n), &n, |b, &n| {
            let parser = take(n);
            b.iter(|| parser(criterion::black_box(input)))
        });
    }
    
    group.finish();
}

fn bench_tag_byte(c: &mut Criterion) {
    let mut group = c.benchmark_group("tag_byte");
    let input = b"hello world";
    
    group.throughput(Throughput::Bytes(1));
    
    group.bench_function("vahi_match", |b| {
        let parser = tag_byte(b'h');
        b.iter(|| parser(criterion::black_box(input)))
    });
    
    group.bench_function("vahi_no_match", |b| {
        let parser = tag_byte(b'x');
        b.iter(|| parser(criterion::black_box(input)))
    });
    
    group.finish();
}

fn bench_tag(c: &mut Criterion) {
    let mut group = c.benchmark_group("tag");
    let input = b"hello world test";
    
    let tags = [
        ("hello", b"hello" as &[u8]),
        ("hello_world", b"hello world" as &[u8]),
        ("notfound", b"notfound" as &[u8]),
    ];
    for (name, tag_str) in tags {
        group.throughput(criterion::Throughput::Bytes(tag_str.len() as u64));
        
        group.bench_with_input(criterion::BenchmarkId::new("vahi_static", name), tag_str, |b, _| {
            let parser = tag(tag_str);
            b.iter(|| parser(criterion::black_box(input)))
        });
    }
    
    group.finish();
}

fn bench_tag_fast(c: &mut Criterion) {
    let mut group = c.benchmark_group("tag_fast");
    let input = b"hello world test";
    
    // Test different tag sizes - need separate arrays for different sizes
    group.throughput(criterion::Throughput::Bytes(5));
    group.bench_function("vahi_5", |b| {
        let tag: &[u8; 5] = b"hello";
        b.iter(|| tag_fast(tag, criterion::black_box(input)))
    });
    
    group.throughput(criterion::Throughput::Bytes(11));
    group.bench_function("vahi_11", |b| {
        let tag: &[u8; 11] = b"hello world";
        b.iter(|| tag_fast(tag, criterion::black_box(input)))
    });
    
    group.throughput(criterion::Throughput::Bytes(8));
    group.bench_function("vahi_8", |b| {
        let tag: &[u8; 8] = b"notfound";
        b.iter(|| tag_fast(tag, criterion::black_box(input)))
    });
    
    group.finish();
}

fn bench_byte_predicate(c: &mut Criterion) {
    let mut group = c.benchmark_group("byte_predicate");
    let input = b"hello world";
    
    group.throughput(Throughput::Bytes(1));
    
    group.bench_function("ascii_digit", |b| {
        let parser = byte(|b| b.is_ascii_digit());
        b.iter(|| parser(criterion::black_box(input)))
    });
    
    group.bench_function("ascii_alpha", |b| {
        let parser = byte(|b| b.is_ascii_alphabetic());
        b.iter(|| parser(criterion::black_box(input)))
    });
    
    group.finish();
}

fn bench_endian_parsers(c: &mut Criterion) {
    let mut group = c.benchmark_group("endian_parsers");
    let input_le = b"\x78\x56\x34\x12\xef\xbe\xad\xde"; // 0x12345678, 0xdeadbeef
    let input_be = b"\x12\x34\x56\x78\xde\xad\xbe\xef"; // 0x12345678, 0xdeadbeef
    
    // u8
    group.throughput(Throughput::Bytes(1));
    group.bench_function("le_u8", |b| {
        let parser = le_u8();
        b.iter(|| parser(criterion::black_box(input_le)))
    });
    
    // u16 LE
    group.throughput(Throughput::Bytes(2));
    group.bench_function("le_u16", |b| {
        let parser = le_u16();
        b.iter(|| parser(criterion::black_box(input_le)))
    });
    group.bench_function("be_u16", |b| {
        let parser = be_u16();
        b.iter(|| parser(criterion::black_box(input_be)))
    });
    
    // u32 LE
    group.throughput(Throughput::Bytes(4));
    group.bench_function("le_u32", |b| {
        let parser = le_u32();
        b.iter(|| parser(criterion::black_box(input_le)))
    });
    group.bench_function("be_u32", |b| {
        let parser = be_u32();
        b.iter(|| parser(criterion::black_box(input_be)))
    });
    
    // u64 LE
    group.throughput(Throughput::Bytes(8));
    group.bench_function("le_u64", |b| {
        let parser = le_u64();
        b.iter(|| parser(criterion::black_box(input_le)))
    });
    group.bench_function("be_u64", |b| {
        let parser = be_u64();
        b.iter(|| parser(criterion::black_box(input_be)))
    });
    
    group.finish();
}

fn bench_leb128(c: &mut Criterion) {
    let mut group = c.benchmark_group("leb128");
    
    // Single byte
    group.throughput(Throughput::Bytes(1));
    group.bench_function("single_byte", |b| {
        let parser = leb128_u64();
        b.iter(|| parser(criterion::black_box(b"\x7f")))
    });
    
    // Multi-byte
    group.throughput(Throughput::Bytes(3));
    group.bench_function("three_bytes", |b| {
        let parser = leb128_u64();
        b.iter(|| parser(criterion::black_box(b"\xe5\x8e\x26"))) // 0x123456
    });
    
    // 10 bytes (max for u64)
    group.throughput(Throughput::Bytes(10));
    group.bench_function("ten_bytes", |b| {
        let parser = leb128_u64();
        b.iter(|| parser(criterion::black_box(b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01")))
    });
    
    group.finish();
}

fn bench_lookup_tables(c: &mut Criterion) {
    let mut group = c.benchmark_group("lookup_tables");
    
    // WHITESPACE_TABLE
    group.bench_function("whitespace_table", |b| {
        let mut count = 0;
        b.iter(|| {
            for &b in b" \t\n\r  \t\n  " {
                if WHITESPACE_TABLE[b as usize] { count += 1; }
            }
            criterion::black_box(count)
        })
    });
    
    // ESCAPE_TABLE
    group.bench_function("escape_table", |b| {
        let mut count = 0;
        b.iter(|| {
            for &b in b"\\\"\\n\\t" {
                if ESCAPE_TABLE[b as usize] != 0 { count += 1; }
            }
            criterion::black_box(count)
        })
    });
    
    // HEX_VAL_TABLE
    group.bench_function("hex_val_table", |b| {
        let mut sum = 0u32;
        b.iter(|| {
            for &b in b"0123456789ABCDEFabcdef" {
                let v = HEX_VAL_TABLE[b as usize];
                if v != 0xFF { sum += v as u32; }
            }
            criterion::black_box(sum)
        })
    });
    
    // NUMBER_START_TABLE
    group.bench_function("number_start_table", |b| {
        let mut count = 0;
        b.iter(|| {
            for &b in b"-+123abc" {
                if NUMBER_START_TABLE[b as usize] { count += 1; }
            }
            criterion::black_box(count)
        })
    });
    
    // IDENT_START_TABLE
    group.bench_function("ident_start_table", |b| {
        let mut count = 0;
        b.iter(|| {
            for &b in b"abcXYZ_" {
                if IDENT_START_TABLE[b as usize] { count += 1; }
            }
            criterion::black_box(count)
        })
    });
    
    // IDENT_CONT_TABLE
    group.bench_function("ident_cont_table", |b| {
        let mut count = 0;
        b.iter(|| {
            for &b in b"abcXYZ_012" {
                if IDENT_CONT_TABLE[b as usize] { count += 1; }
            }
            criterion::black_box(count)
        })
    });
    
    group.finish();
}

criterion_group!(
    core_benches,
    bench_take,
    bench_tag_byte,
    bench_tag,
    bench_tag_fast,
    bench_byte_predicate,
    bench_endian_parsers,
    bench_leb128,
    bench_lookup_tables
);

criterion_main!(core_benches);