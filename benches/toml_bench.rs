use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use vahi_buf::combinator::{
    toml_bare_key, toml_dotted_key, toml_value, 
    toml_array_parser, toml_inline_table_parser,
    toml_table_header, parse_toml,
};

const SIMPLE_TOML: &[u8] = b"title = \"test\"\nversion = 1\nenabled = true";
const ARRAY_TOML: &[u8] = b"name = \"test\"\ntags = [\"a\", \"b\", \"c\"]\ndependencies = [\"dep1\", \"dep2\"]\n";
const INLINE_TABLE_TOML: &[u8] = b"server = { host = \"localhost\", port = 8080 }\ndatabase = { name = \"test\", max_connections = 100 }";
const TABLE_HEADER_TOML: &[u8] = b"[package]\nname = \"my_app\"\nversion = \"1.0.0\"\n[dependencies]\nserde = \"1.0\"";
const COMPLEX_TOML: &[u8] = br#"
title = "TOML Example"
[owner]
name = "Tom Preston-Werner"
dob = 1979-05-27T07:32:00-08:00

[database]
server = "192.168.1.1"
ports = [ 8001, 8002, 8003 ]
connection_max = 5000
enabled = true

[servers]
  [servers.alpha]
  ip = "10.0.0.1"
  role = "frontend"

  [servers.beta]
  ip = "10.0.0.2"
  role = "backend"
"#;

fn bench_toml_bare_key(c: &mut Criterion) {
    let mut group = c.benchmark_group("toml_bare_key");
    let test_key = b"bare_key";
    group.throughput(criterion::Throughput::Bytes(test_key.len() as u64));
    
    group.bench_function("vahi", |b| {
        let parser = toml_bare_key::<64>();
        b.iter(|| parser(criterion::black_box(test_key)))
    });
    
    group.finish();
}

fn bench_toml_dotted_key(c: &mut Criterion) {
    let mut group = c.benchmark_group("toml_dotted_key");
    let test_key = b"parent.child.grandchild";
    group.throughput(criterion::Throughput::Bytes(test_key.len() as u64));
    
    group.bench_function("vahi", |b| {
        let parser = toml_dotted_key::<64>();
        b.iter(|| parser(criterion::black_box(test_key)))
    });
    
    group.finish();
}

fn bench_toml_value(c: &mut Criterion) {
    let mut group = c.benchmark_group("toml_value");
    
    for (name, input) in [
        ("string", b"\"hello world\"" as &[u8]),
        ("integer", b"42"),
        ("float", b"3.14159"),
        ("bool_true", b"true"),
        ("bool_false", b"false"),
        ("datetime", b"2024-01-15T10:30:00Z"),
    ] {
        group.throughput(criterion::Throughput::Bytes(input.len() as u64));
        
        group.bench_with_input(criterion::BenchmarkId::new("vahi", name), input, |b, input| {
            let parser = toml_value::<64, 16>();
            b.iter(|| parser(criterion::black_box(input)))
        });
    }
    
    group.finish();
}

fn bench_toml_array(c: &mut Criterion) {
    let mut group = c.benchmark_group("toml_array");
    let test_array = b"[1, 2, 3, 4, 5]";
    group.throughput(criterion::Throughput::Bytes(test_array.len() as u64));
    
    group.bench_function("vahi", |b| {
        let parser = toml_array_parser::<64, 16>();
        b.iter(|| parser(criterion::black_box(test_array)))
    });
    
    group.finish();
}

fn bench_toml_inline_table(c: &mut Criterion) {
    let mut group = c.benchmark_group("toml_inline_table");
    let test_table = b"{ key1 = \"value1\", key2 = 42, key3 = true }";
    group.throughput(criterion::Throughput::Bytes(test_table.len() as u64));
    
    group.bench_function("vahi", |b| {
        let parser = toml_inline_table_parser::<64, 16>();
        b.iter(|| parser(criterion::black_box(test_table)))
    });
    
    group.finish();
}

fn bench_toml_table_header(c: &mut Criterion) {
    let mut group = c.benchmark_group("toml_table_header");
    let test_header = b"[database.connection]";
    group.throughput(criterion::Throughput::Bytes(test_header.len() as u64));
    
    group.bench_function("vahi", |b| {
        let parser = toml_table_header::<64>();
        b.iter(|| parser(criterion::black_box(test_header)))
    });
    
    group.finish();
}

fn bench_parse_toml(c: &mut Criterion) {
    let mut group = c.benchmark_group("parse_toml");
    
    for (name, input) in [
        ("simple", SIMPLE_TOML),
        ("array", ARRAY_TOML),
        ("inline_table", INLINE_TABLE_TOML),
        ("table_header", TABLE_HEADER_TOML),
        ("complex", COMPLEX_TOML),
    ] {
        group.throughput(criterion::Throughput::Bytes(input.len() as u64));
        
        group.bench_with_input(criterion::BenchmarkId::new("vahi", name), input, |b, input| {
            b.iter(|| parse_toml::<64, 16>(criterion::black_box(input)))
        });
    }
    
    group.finish();
}

#[cfg(feature = "alloc")]
fn bench_comparison_toml(c: &mut Criterion) {
    use toml;
    
    let mut group = c.benchmark_group("toml_comparison");
    
    for (name, input) in [
        ("simple", SIMPLE_TOML),
        ("complex", COMPLEX_TOML),
    ] {
        group.throughput(criterion::Throughput::Bytes(input.len() as u64));
        
        group.bench_with_input(criterion::BenchmarkId::new("toml_crate", name), input, |b, input| {
            b.iter(|| toml::from_str::<toml::Value>(std::str::from_utf8(input).unwrap()))
        });
        
        group.bench_with_input(criterion::BenchmarkId::new("vahi_combinator", name), input, |b, input| {
            b.iter(|| parse_toml::<64, 16>(criterion::black_box(input)))
        });
    }
    
    group.finish();
}

#[cfg(feature = "alloc")]
criterion_group!(
    toml_benches,
    bench_toml_bare_key,
    bench_toml_dotted_key,
    bench_toml_value,
    bench_toml_array,
    bench_toml_inline_table,
    bench_toml_table_header,
    bench_parse_toml,
    bench_comparison_toml
);

#[cfg(not(feature = "alloc"))]
criterion_group!(
    toml_benches,
    bench_toml_bare_key,
    bench_toml_dotted_key,
    bench_toml_value,
    bench_toml_array,
    bench_toml_inline_table,
    bench_toml_table_header,
    bench_parse_toml
);

criterion_main!(toml_benches);