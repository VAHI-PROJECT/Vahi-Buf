use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use vahi_buf::combinator::{
    http_request_line, http_status_line, http_header, http_headers, 
    http_request, http_response, http_chunked,
};

const SIMPLE_REQUEST: &[u8] = b"GET /api/users HTTP/1.1\r\nHost: example.com\r\n\r\n";
const COMPLEX_REQUEST: &[u8] = b"POST /api/data HTTP/1.1\r\nHost: example.com\r\nContent-Type: application/json\r\nContent-Length: 123\r\nAuthorization: Bearer token123\r\nUser-Agent: test/1.0\r\nAccept: */*\r\n\r\n";
const SIMPLE_RESPONSE: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 42\r\n\r\n";
const CHUNKED_RESPONSE: &[u8] = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nHello\r\n6\r\n World\r\n0\r\n\r\n";
const MANY_HEADERS: &[u8] = b"GET / HTTP/1.1\r\nHost: example.com\r\nAccept: text/html\r\nAccept-Language: en-US\r\nAccept-Encoding: gzip, deflate\r\nConnection: keep-alive\r\nUpgrade-Insecure-Requests: 1\r\nCache-Control: max-age=0\r\nUser-Agent: Mozilla/5.0\r\nCookie: session=abc123\r\nX-Custom-Header: value1\r\nX-Another-Header: value2\r\n\r\n";

fn bench_http_request_line(c: &mut Criterion) {
    let mut group = c.benchmark_group("http_request_line");
    group.throughput(criterion::Throughput::Bytes(SIMPLE_REQUEST.len() as u64));
    
    group.bench_function("vahi_simple", |b| {
        let parser = http_request_line::<64, 16>();
        b.iter(|| parser(criterion::black_box(SIMPLE_REQUEST)))
    });
    
    group.bench_function("vahi_complex", |b| {
        let parser = http_request_line::<64, 16>();
        b.iter(|| parser(criterion::black_box(COMPLEX_REQUEST)))
    });
    
    group.finish();
}

fn bench_http_status_line(c: &mut Criterion) {
    let mut group = c.benchmark_group("http_status_line");
    group.throughput(criterion::Throughput::Bytes(SIMPLE_RESPONSE.len() as u64));
    
    group.bench_function("vahi_simple", |b| {
        let parser = http_status_line::<16>();
        b.iter(|| parser(criterion::black_box(SIMPLE_RESPONSE)))
    });
    
    group.finish();
}

fn bench_http_header(c: &mut Criterion) {
    let mut group = c.benchmark_group("http_header");
    let test_header = b"Content-Type: application/json; charset=utf-8";
    group.throughput(criterion::Throughput::Bytes(test_header.len() as u64));
    
    group.bench_function("vahi_single", |b| {
        let parser = http_header::<64, 128>();
        b.iter(|| parser(criterion::black_box(test_header)))
    });
    
    group.finish();
}

fn bench_http_headers(c: &mut Criterion) {
    let mut group = c.benchmark_group("http_headers");
    
    for (name, input) in [("few", SIMPLE_REQUEST), ("many", MANY_HEADERS)] {
        group.throughput(criterion::Throughput::Bytes(input.len() as u64));
        
        group.bench_with_input(criterion::BenchmarkId::new("vahi", name), input, |b, input| {
            let parser = http_headers::<64, 128, 16>(16);
            b.iter(|| parser(criterion::black_box(input)))
        });
    }
    
    group.finish();
}

fn bench_http_request(c: &mut Criterion) {
    let mut group = c.benchmark_group("http_request");
    
    for (name, input) in [("simple", SIMPLE_REQUEST), ("complex", COMPLEX_REQUEST), ("many_headers", MANY_HEADERS)] {
        group.throughput(criterion::Throughput::Bytes(input.len() as u64));
        
        group.bench_with_input(criterion::BenchmarkId::new("vahi", name), input, |b, input| {
            let parser = http_request::<64, 16, 64, 128, 16>(16);
            b.iter(|| parser(criterion::black_box(input)))
        });
    }
    
    group.finish();
}

fn bench_http_response(c: &mut Criterion) {
    let mut group = c.benchmark_group("http_response");
    
    for (name, input) in [("simple", SIMPLE_RESPONSE), ("chunked", CHUNKED_RESPONSE)] {
        group.throughput(criterion::Throughput::Bytes(input.len() as u64));
        
        group.bench_with_input(criterion::BenchmarkId::new("vahi", name), input, |b, input| {
            let parser = http_response::<16, 64, 128, 16>(16);
            b.iter(|| parser(criterion::black_box(input)))
        });
    }
    
    group.finish();
}

fn bench_http_chunked(c: &mut Criterion) {
    let mut group = c.benchmark_group("http_chunked");
    group.throughput(criterion::Throughput::Bytes(CHUNKED_RESPONSE.len() as u64));
    
    group.bench_function("vahi", |b| {
        let parser = http_chunked::<16>();
        b.iter(|| parser(criterion::black_box(CHUNKED_RESPONSE)))
    });
    
    group.finish();
}

criterion_group!(
    http_benches,
    bench_http_request_line,
    bench_http_status_line,
    bench_http_header,
    bench_http_headers,
    bench_http_request,
    bench_http_response,
    bench_http_chunked
);

criterion_main!(http_benches);