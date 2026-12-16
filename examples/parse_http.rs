//! HTTP parsing example using vahi-buf parser combinators.

use vahi_buf::combinator::*;

fn main() {
    // Example 1: Parse HTTP request line
    let request_line = b"GET /api/users HTTP/1.1\r\n";
    let ((method, path, major, minor), _rest) = http_request_line::<16, 64>()(request_line)
        .expect("Failed to parse request line");
    println!("Request: {} {} HTTP/{}.{}", method.as_str(), path.as_str(), major, minor);

    // Example 2: Parse HTTP response status line
    let status_line = b"HTTP/1.1 200 OK\r\n";
    let ((major, minor, code, reason), _rest) = http_status_line::<64>()(status_line)
        .expect("Failed to parse status line");
    println!("Response: HTTP/{}.{} {} {}", major, minor, code, reason.as_str());

    // Example 3: Parse HTTP headers
    let headers_data = b"Content-Type: application/json\r\nContent-Length: 123\r\nX-Custom: value\r\n\r\n";
    let (headers, _rest) = http_headers::<32, 128, 16>(16)(headers_data)
        .expect("Failed to parse headers");
    println!("Parsed {} headers:", headers.len());
    for (name, value) in headers.iter() {
        println!("  {}: {}", name.as_str(), value.as_str());
    }

    // Example 4: Parse full HTTP request
    let full_request = b"GET /api/data HTTP/1.1\r\nHost: example.com\r\nUser-Agent: test/1.0\r\nAccept: */*\r\n\r\n";
    let ((method, path, major, minor, headers), _rest) = 
        http_request::<16, 64, 32, 128, 16>(16)(full_request)
        .expect("Failed to parse HTTP request");
    println!("\nFull HTTP Request:");
    println!("  {} {} HTTP/{}.{}", method.as_str(), path.as_str(), major, minor);
    for (name, value) in headers.iter() {
        println!("  {}: {}", name.as_str(), value.as_str());
    }

    // Example 5: Parse full HTTP response
    let full_response = b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: 42\r\n\r\n";
    let ((major, minor, code, reason, headers), _rest) = 
        http_response::<64, 32, 128, 16>(16)(full_response)
        .expect("Failed to parse HTTP response");
    println!("\nFull HTTP Response:");
    println!("  HTTP/{}.{} {} {}", major, minor, code, reason.as_str());
    for (name, value) in headers.iter() {
        println!("  {}: {}", name.as_str(), value.as_str());
    }

    // Example 6: Parse chunked transfer encoding
    let chunked = b"5\r\nHello\r\n6\r\n World\r\n0\r\n\r\n";
    let (chunks, _rest) = http_chunked::<64>()(chunked)
        .expect("Failed to parse chunked encoding");
    println!("\nChunked encoding:");
    for chunk in chunks.iter() {
        println!("  Chunk: {}", chunk.as_str());
    }

    println!("\nAll HTTP parsing examples completed successfully!");
}