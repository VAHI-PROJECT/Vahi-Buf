//! TOML parsing example using vahi-buf parser combinators.

use vahi_buf::combinator::*;

fn main() {
    // Example 1: Parse simple TOML
    let toml1 = r#"
title = "TOML Example"
version = 1
enabled = true
"#;
    let (table, _rest) = parse_toml::<64, 16>(toml1.as_bytes()).expect("Failed to parse TOML");
    println!("Simple TOML:");
    for (key, value) in table.iter() {
        println!("  {} = {:?}", key.as_str(), value);
    }

    // Example 2: Parse TOML with array
    let toml2 = r#"
name = "my-project"
tags = ["rust", "parser", "toml"]
dependencies = ["serde", "vahi-buf"]
"#;
    let (table2, _rest) = parse_toml::<64, 16>(toml2.as_bytes()).expect("Failed to parse TOML");
    println!("\nTOML with arrays:");
    for (key, value) in table2.iter() {
        println!("  {} = {:?}", key.as_str(), value);
    }

    // Example 3: Parse TOML with inline table
    let toml3 = r#"
server = { host = "localhost", port = 8080 }
database = { host = "db.example.com", port = 5432 }
"#;
    let (table3, _rest) = parse_toml::<64, 16>(toml3.as_bytes()).expect("Failed to parse TOML");
    println!("\nTOML with inline tables:");
    for (key, value) in table3.iter() {
        println!("  {} = {:?}", key.as_str(), value);
    }

    // Example 4: Parse TOML with table headers
    let toml4 = r#"
[package]
name = "my-crate"
version = "0.1.0"

[dependencies]
serde = "1.0"
vahi-buf = "0.1"

[[bench]]
name = "bench_io"
"#;
    let (table4, _rest) = parse_toml::<64, 16>(toml4.as_bytes()).expect("Failed to parse TOML");
    println!("\nTOML with table headers (parsed as flat key-value):");
    for (key, value) in table4.iter() {
        println!("  {} = {:?}", key.as_str(), value);
    }

    // Example 5: Parse TOML with different value types
    let toml5 = r#"
integer = 42
float = 3.14
negative = -10
scientific = 1e5
datetime = 2024-01-15T10:30:00Z
string_basic = "hello\nworld"
string_literal = 'no escapes'
"#;
    let (table5, _rest) = parse_toml::<64, 16>(toml5.as_bytes()).expect("Failed to parse TOML");
    println!("\nTOML with various value types:");
    for (key, value) in table5.iter() {
        println!("  {} = {:?}", key.as_str(), value);
    }

    // Example 6: Using combinators directly
    let key_parser = toml_key::<32>();
    let value_parser = toml_value::<64, 16>();
    
    let input = b"my_key = \"value\"";
    let (key, rest) = key_parser(input).expect("Failed to parse key");
    println!("\nDirect combinator usage - key: {}", key.as_str());
    
    let input2 = rest.trim_ascii_start();
    if input2.first() == Some(&b'=') {
        let input3 = &input2[1..].trim_ascii_start();
        let (value, _rest) = value_parser(input3).expect("Failed to parse value");
        println!("Direct combinator usage - value: {:?}", value);
    }

    // Example 7: Dynamic capacity (requires alloc feature)
    #[cfg(feature = "alloc")]
    {
        use vahi_buf::combinator::TomlValueDyn;
        let toml6 = r#"dynamic = "works with alloc feature""#;
        // Note: parse_toml_dyn would need to be added for full dynamic support
        println!("\nDynamic TOML parsing available with alloc feature");
    }

    println!("\nAll TOML parsing examples completed successfully!");
}