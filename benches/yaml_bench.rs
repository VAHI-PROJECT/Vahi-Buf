use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use vahi_buf::combinator::{
    yaml_scalar, yaml_sequence, yaml_mapping, yaml_value, 
    yaml_tag, yaml_anchor, yaml_alias, parse_yaml,
};

const SIMPLE_YAML: &[u8] = b"name: test\nversion: 1\nenabled: true";
const SEQUENCE_YAML: &[u8] = b"- item1\n- item2\n- item3";
const MAPPING_YAML: &[u8] = b"key1: value1\nkey2: value2\nkey3: value3";
const COMPLEX_YAML: &[u8] = br#"
name: Test App
version: 1.0
settings:
  debug: true
  port: 8080
  hosts:
    - localhost
    - 127.0.0.1
database:
  host: localhost
  port: 5432
  name: testdb
"#;
const ANCHOR_YAML: &[u8] = b"default: &default\n  host: localhost\n  port: 8080\nserver:\n  <<: *default\n  name: myserver";

fn bench_yaml_scalar(c: &mut Criterion) {
    let mut group = c.benchmark_group("yaml_scalar");
    
    for (name, input) in [
        ("string", b"hello world" as &[u8]),
        ("integer", b"42"),
        ("float", b"3.14"),
        ("bool", b"true"),
        ("null", b"~"),
    ] {
        group.throughput(criterion::Throughput::Bytes(input.len() as u64));
        
        group.bench_with_input(criterion::BenchmarkId::new("vahi", name), input, |b, input| {
            let parser = yaml_scalar::<64>();
            b.iter(|| parser(criterion::black_box(input)))
        });
    }
    
    group.finish();
}

fn bench_yaml_sequence(c: &mut Criterion) {
    let mut group = c.benchmark_group("yaml_sequence");
    
    for (name, input) in [
        ("block", SEQUENCE_YAML),
        ("flow", b"[item1, item2, item3]"),
    ] {
        group.throughput(criterion::Throughput::Bytes(input.len() as u64));
        
        group.bench_with_input(criterion::BenchmarkId::new("vahi", name), input, |b, input| {
            let parser = yaml_sequence::<64, 16>();
            b.iter(|| parser(criterion::black_box(input)))
        });
    }
    
    group.finish();
}

fn bench_yaml_mapping(c: &mut Criterion) {
    let mut group = c.benchmark_group("yaml_mapping");
    
    for (name, input) in [
        ("block", MAPPING_YAML),
        ("flow", b"{key1: value1, key2: value2}"),
    ] {
        group.throughput(criterion::Throughput::Bytes(input.len() as u64));
        
        group.bench_with_input(criterion::BenchmarkId::new("vahi", name), input, |b, input| {
            let parser = yaml_mapping::<64, 16>();
            b.iter(|| parser(criterion::black_box(input)))
        });
    }
    
    group.finish();
}

fn bench_yaml_value(c: &mut Criterion) {
    let mut group = c.benchmark_group("yaml_value");
    
    for (name, input) in [
        ("string", b"\"hello\"" as &[u8]),
        ("integer", b"42"),
        ("float", b"3.14"),
        ("bool", b"true"),
        ("sequence", SEQUENCE_YAML),
        ("mapping", MAPPING_YAML),
    ] {
        group.throughput(criterion::Throughput::Bytes(input.len() as u64));
        
        group.bench_with_input(criterion::BenchmarkId::new("vahi", name), input, |b, input| {
            let parser = yaml_value::<64, 16>();
            b.iter(|| parser(criterion::black_box(input)))
        });
    }
    
    group.finish();
}

fn bench_yaml_tag(c: &mut Criterion) {
    let mut group = c.benchmark_group("yaml_tag");
    let test_tag = b"!!str hello";
    group.throughput(criterion::Throughput::Bytes(test_tag.len() as u64));
    
    group.bench_function("vahi", |b| {
        let parser = yaml_tag::<64>();
        b.iter(|| parser(criterion::black_box(test_tag)))
    });
    
    group.finish();
}

fn bench_yaml_anchor(c: &mut Criterion) {
    let mut group = c.benchmark_group("yaml_anchor");
    let test_anchor = b"&anchor value";
    group.throughput(criterion::Throughput::Bytes(test_anchor.len() as u64));
    
    group.bench_function("vahi", |b| {
        let parser = yaml_anchor::<64>();
        b.iter(|| parser(criterion::black_box(test_anchor)))
    });
    
    group.finish();
}

fn bench_yaml_alias(c: &mut Criterion) {
    let mut group = c.benchmark_group("yaml_alias");
    let test_alias = b"*anchor";
    group.throughput(criterion::Throughput::Bytes(test_alias.len() as u64));
    
    group.bench_function("vahi", |b| {
        let parser = yaml_alias::<64>();
        b.iter(|| parser(criterion::black_box(test_alias)))
    });
    
    group.finish();
}

fn bench_parse_yaml(c: &mut Criterion) {
    let mut group = c.benchmark_group("parse_yaml");
    
    for (name, input) in [
        ("simple", SIMPLE_YAML),
        ("sequence", SEQUENCE_YAML),
        ("mapping", MAPPING_YAML),
        ("complex", COMPLEX_YAML),
        ("anchor", ANCHOR_YAML),
    ] {
        group.throughput(criterion::Throughput::Bytes(input.len() as u64));
        
        group.bench_with_input(criterion::BenchmarkId::new("vahi", name), input, |b, input| {
            b.iter(|| parse_yaml::<64, 16>(criterion::black_box(input)))
        });
    }
    
    group.finish();
}

#[cfg(feature = "alloc")]
fn bench_comparison_yaml(c: &mut Criterion) {
    let mut group = c.benchmark_group("yaml_comparison");
    
    for (name, input) in [
        ("simple", SIMPLE_YAML),
        ("complex", COMPLEX_YAML),
    ] {
        group.throughput(criterion::Throughput::Bytes(input.len() as u64));
        
        group.bench_with_input(criterion::BenchmarkId::new("yaml_rust", name), input, |b, input| {
            b.iter(|| yaml_rust::YamlLoader::load_from_str(std::str::from_utf8(input).unwrap()))
        });
        
        group.bench_with_input(criterion::BenchmarkId::new("vahi_combinator", name), input, |b, input| {
            b.iter(|| parse_yaml::<64, 16>(criterion::black_box(input)))
        });
    }
    
    group.finish();
}

#[cfg(feature = "alloc")]
criterion_group!(
    yaml_benches,
    bench_yaml_scalar,
    bench_yaml_sequence,
    bench_yaml_mapping,
    bench_yaml_value,
    bench_yaml_tag,
    bench_yaml_anchor,
    bench_yaml_alias,
    bench_parse_yaml,
    bench_comparison_yaml
);

#[cfg(not(feature = "alloc"))]
criterion_group!(
    yaml_benches,
    bench_yaml_scalar,
    bench_yaml_sequence,
    bench_yaml_mapping,
    bench_yaml_value,
    bench_yaml_tag,
    bench_yaml_anchor,
    bench_yaml_alias,
    bench_parse_yaml
);

criterion_main!(yaml_benches);