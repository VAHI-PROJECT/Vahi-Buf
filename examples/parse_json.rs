//! JSON parsing example using vahi-buf parser combinators.

use vahi_buf::{combinator::*, BoundedString, BoundedVec};

fn main() {
    // Example 1: Parse a simple JSON object
    let json = br#"{"name": "Alice", "age": 30, "active": true}"#;
    let (value, _rest) = parse_json::<64, 16>(json, 8).expect("Failed to parse JSON");
    println!("Parsed JSON: {:?}", value);

    // Example 2: Parse JSON with nested array
    let json2 = br#"{"users": ["Alice", "Bob", "Charlie"], "count": 3}"#;
    let (value2, _rest) = parse_json::<64, 16>(json2, 8).expect("Failed to parse JSON");
    println!("Parsed JSON with array: {:?}", value2);

    // Example 3: Parse JSON with nested object
    let json3 = br#"{"config": {"host": "localhost", "port": 8080, "ssl": false}}"#;
    let (value3, _rest) = parse_json::<64, 16>(json3, 8).expect("Failed to parse JSON");
    println!("Parsed JSON with nested object: {:?}", value3);

    // Example 4: Parse JSON array
    let json4 = br#"[1, 2, 3, 4, 5]"#;
    let (value4, _rest) = parse_json::<64, 16>(json4, 8).expect("Failed to parse JSON");
    println!("Parsed JSON array: {:?}", value4);

    // Example 5: Using the combinator directly for custom parsing
    let json5 = br#"{"items": [{"id": 1, "name": "Item 1"}, {"id": 2, "name": "Item 2"}]}"#;
    let mut parser = json_value::<64, 16>(8);
    let (value5, _rest) = parser(json5).expect("Failed to parse JSON");
    println!("Parsed with json_value combinator: {:?}", value5);

    // Example 6: Dynamic capacity (requires alloc feature)
    #[cfg(feature = "alloc")]
    {
        use vahi_buf::combinator::JsonValueDyn;
        let json6 = br#"{"dynamic": "works", "with": ["alloc", "feature"]}"#;
        let (value6, _rest) = parse_json_dyn(json6, 8, 64, 16).expect("Failed to parse JSON");
        println!("Parsed dynamic JSON: {:?}", value6);
    }

    println!("\nAll JSON parsing examples completed successfully!");
}