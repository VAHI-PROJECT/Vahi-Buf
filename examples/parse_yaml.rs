//! YAML parsing example using vahi-buf parser combinators.

use vahi_buf::combinator::*;

fn main() {
    // Example 1: Parse simple YAML mapping (no leading newline)
    let yaml1 = "name: Alice\nage: 30\nactive: true";
    let (value, _rest) = parse_yaml::<64, 16>(yaml1.as_bytes()).expect("Failed to parse YAML");
    println!("Simple YAML mapping: {:?}", value);

    // Example 2: Parse YAML with block sequence (top-level)
    let yaml2 = "- apple\n- banana\n- cherry";
    let (value2, _rest) = parse_yaml::<64, 16>(yaml2.as_bytes()).expect("Failed to parse YAML");
    println!("\nYAML with block sequence: {:?}", value2);

    // Example 3: Parse YAML with flow style sequence
    let yaml3 = "[red, green, blue]";
    let (value3, _rest) = parse_yaml::<64, 16>(yaml3.as_bytes()).expect("Failed to parse YAML");
    println!("\nYAML with flow sequence: {:?}", value3);

    // Example 4: Parse YAML with flow style mapping (top-level)
    let yaml4 = "{host: localhost, port: 8080, debug: true}";
    let (value4, _rest) = parse_yaml::<64, 16>(yaml4.as_bytes()).expect("Failed to parse YAML");
    println!("\nYAML with flow mapping: {:?}", value4);

    // Example 5: Parse YAML with plain scalars (no spaces in values)
    let yaml5 = "plain: plainstring\nother: anothervalue";
    let (value5, _rest) = parse_yaml::<128, 16>(yaml5.as_bytes()).expect("Failed to parse YAML");
    println!("\nYAML with plain scalars: {:?}", value5);

    // Example 6: Parse YAML with block sequence of numbers
    let yaml6 = "- 8080\n- 8443";
    let (value6, _rest) = parse_yaml::<64, 16>(yaml6.as_bytes()).expect("Failed to parse YAML");
    println!("\nYAML with block sequence of numbers: {:?}", value6);

    // Example 6: Using combinators directly
    let scalar_parser = yaml_scalar::<64>();
    let sequence_parser = yaml_sequence::<64, 16>();
    
    let input = b"  hello world";
    let (scalar, _rest) = scalar_parser(input).expect("Failed to parse scalar");
    println!("\nDirect combinator - scalar: {:?}", scalar);
    
    let input2 = b"  - item1\n  - item2";
    let (sequence, _rest) = sequence_parser(input2).expect("Failed to parse sequence");
    println!("Direct combinator - sequence: {:?}", sequence);

    // Example 7: Dynamic capacity (requires alloc feature)
    #[cfg(feature = "alloc")]
    {
        use vahi_buf::combinator::YamlValueDyn;
        println!("\nDynamic YAML parsing available with alloc feature");
    }

    println!("\nAll YAML parsing examples completed successfully!");
}