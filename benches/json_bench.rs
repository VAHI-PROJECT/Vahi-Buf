use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use vahi_buf::combinator_optimized::{
    parse_json_arena, skip_whitespace, escaped_string_opt, number_string_opt,
    json_string_opt, json_number_opt, json_atom_opt, ParseArena,
};
use vahi_buf::{combinator::*};

const SMALL_JSON: &[u8] = br#"{"name":"test","value":42,"active":true}"#;
const MEDIUM_JSON: &[u8] = br#"{"users":[{"id":1,"name":"Alice","email":"alice@example.com","tags":["admin","user"],"meta":{"created":"2024-01-01","updated":"2024-01-15"}},{"id":2,"name":"Bob","email":"bob@example.com","tags":["user"],"meta":{"created":"2024-02-01","updated":"2024-02-10"}},{"id":3,"name":"Charlie","email":"charlie@example.com","tags":["guest"],"meta":{"created":"2024-03-01","updated":"2024-03-05"}}],"total":3,"page":1}"#;
const LARGE_JSON: &[u8] = br#"{"users":[{"id":1,"name":"User1","email":"user1@example.com"},{"id":2,"name":"User2","email":"user2@example.com"},{"id":3,"name":"User3","email":"user3@example.com"},{"id":4,"name":"User4","email":"user4@example.com"},{"id":5,"name":"User5","email":"user5@example.com"},{"id":6,"name":"User6","email":"user6@example.com"},{"id":7,"name":"User7","email":"user7@example.com"},{"id":8,"name":"User8","email":"user8@example.com"},{"id":9,"name":"User9","email":"user9@example.com"},{"id":10,"name":"User10","email":"user10@example.com"}],"total":100,"page":1,"per_page":10}"#;
const WHITESPACE_HEAVY: &[u8] = b"   \t\n\r  \t  \n  \r\n    \t  ";



fn bench_escaped_string(c: &mut Criterion) {
    let mut group = c.benchmark_group("escaped_string");
    let test_str = br#""Hello\nWorld\t\"Quote\"\\Backslash\u0041\u{1F600}""#;
    group.throughput(criterion::Throughput::Bytes(test_str.len() as u64));
    
    group.bench_function("vahi_optimized_64", |b| {
        let parser = escaped_string_opt::<64>(b'"');
        b.iter(|| parser(criterion::black_box(test_str)))
    });
    
    group.bench_function("vahi_optimized_128", |b| {
        let parser = escaped_string_opt::<128>(b'"');
        b.iter(|| parser(criterion::black_box(test_str)))
    });
    
    group.finish();
}

fn bench_number_string(c: &mut Criterion) {
    let mut group = c.benchmark_group("number_string");
    let test_num = b"-1234567890.123456789e+10";
    group.throughput(criterion::Throughput::Bytes(test_num.len() as u64));
    
    group.bench_function("vahi_optimized_32", |b| {
        let parser = number_string_opt::<32>();
        b.iter(|| parser(criterion::black_box(test_num)))
    });
    
    group.bench_function("vahi_optimized_64", |b| {
        let parser = number_string_opt::<64>();
        b.iter(|| parser(criterion::black_box(test_num)))
    });
    
    group.finish();
}

fn bench_json_string(c: &mut Criterion) {
    let mut group = c.benchmark_group("json_string");
    let test_str = br#""JSON string with \n escapes and \u0041 unicode""#;
    group.throughput(criterion::Throughput::Bytes(test_str.len() as u64));
    
    group.bench_function("vahi_optimized_64", |b| {
        let parser = json_string_opt::<64>();
        b.iter(|| parser(criterion::black_box(test_str)))
    });
    
    group.finish();
}

fn bench_json_number(c: &mut Criterion) {
    let mut group = c.benchmark_group("json_number");
    let test_num = b"1234567890.12345";
    group.throughput(criterion::Throughput::Bytes(test_num.len() as u64));
    
    group.bench_function("vahi_optimized_32", |b| {
        let parser = json_number_opt::<32>();
        b.iter(|| parser(criterion::black_box(test_num)))
    });
    
    group.finish();
}

fn bench_json_atom(c: &mut Criterion) {
    let mut group = c.benchmark_group("json_atom");
    group.throughput(criterion::Throughput::Elements(1));
    
    group.bench_function("true", |b| {
        let parser = json_atom_opt();
        b.iter(|| parser(criterion::black_box(b"true")))
    });
    
    group.bench_function("false", |b| {
        let parser = json_atom_opt();
        b.iter(|| parser(criterion::black_box(b"false")))
    });
    
    group.bench_function("null", |b| {
        let parser = json_atom_opt();
        b.iter(|| parser(criterion::black_box(b"null")))
    });
    
    group.finish();
}

fn bench_json_arena(c: &mut Criterion) {
    let mut group = c.benchmark_group("json_arena");
    
    for (name, input) in [("small", SMALL_JSON), ("medium", MEDIUM_JSON), ("large", LARGE_JSON)] {
        group.throughput(criterion::Throughput::Bytes(input.len() as u64));
        
        group.bench_with_input(criterion::BenchmarkId::new("parse_json_arena", name), input, |b, input| {
            let mut arena = ParseArena::<8192>::new();
            b.iter(|| {
                arena.reset();
                let _ = parse_json_arena::<128, 32, 8192>(&mut arena, criterion::black_box(input), 10);
            })
        });
    }
    
    group.finish();
}

fn bench_json_combinator(c: &mut Criterion) {
    let mut group = c.benchmark_group("json_combinator");
    
    for (name, input) in [("small", SMALL_JSON), ("medium", MEDIUM_JSON), ("large", LARGE_JSON)] {
        group.throughput(criterion::Throughput::Bytes(input.len() as u64));
        
        group.bench_with_input(criterion::BenchmarkId::new("json_value_combinator", name), input, |b, input| {
            let parser = json_value::<128, 32>(10);
            b.iter(|| parser(criterion::black_box(input)))
        });
    }
    
    group.finish();
}

#[cfg(feature = "alloc")]
fn bench_comparison_json(c: &mut Criterion) {
    use serde_json;
    
    let mut group = c.benchmark_group("json_comparison");
    
    for (name, input) in [("small", SMALL_JSON), ("medium", MEDIUM_JSON), ("large", LARGE_JSON)] {
        group.throughput(criterion::Throughput::Bytes(input.len() as u64));
        
        group.bench_with_input(criterion::BenchmarkId::new("serde_json", name), input, |b, input| {
            b.iter(|| serde_json::from_slice::<serde_json::Value>(criterion::black_box(input)))
        });
        
        group.bench_with_input(criterion::BenchmarkId::new("vahi_arena", name), input, |b, input| {
            let mut arena = ParseArena::<8192>::new();
            b.iter(|| {
                arena.reset();
                let _ = parse_json_arena::<128, 32, 8192>(&mut arena, criterion::black_box(input), 10);
            })
        });
        
        group.bench_with_input(criterion::BenchmarkId::new("vahi_combinator", name), input, |b, input| {
            let parser = json_value::<128, 32>(10);
            b.iter(|| parser(criterion::black_box(input)))
        });
    }
    
    group.finish();
}



#[cfg(feature = "alloc")]
criterion_group!(
    json_benches,
    bench_escaped_string,
    bench_number_string,
    bench_json_string,
    bench_json_number,
    bench_json_atom,
    bench_json_arena,
    bench_json_combinator,
    bench_comparison_json
);

#[cfg(not(feature = "alloc"))]
criterion_group!(
    json_benches,
    bench_escaped_string,
    bench_number_string,
    bench_json_string,
    bench_json_number,
    bench_json_atom,
    bench_json_arena,
    bench_json_combinator
);

criterion_main!(json_benches);