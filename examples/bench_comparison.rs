use std::hint::black_box;
use std::io::Read;
use std::time::Instant;
use vahi_buf::FixedSizeParseable;

const ITERATIONS: usize = 100_000;
const DATA_SIZE: usize = 4096;

#[repr(C)]
#[derive(Copy, Clone)]
struct Entry {
    id: u32,
    val: u32,
}

// SAFETY: Entry is #[repr(C)] and contains only u32 fields.
unsafe impl FixedSizeParseable for Entry {}

fn parse_entry(buf: &[u8]) -> Option<(Entry, &[u8])> {
    if buf.len() < 8 {
        return None;
    }
    let id = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    let val = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
    Some((Entry { id, val }, &buf[8..]))
}

// ============================================================================
// 1. RAW POINTER (fastest possible - unsafe, no bounds)
// ============================================================================
fn raw_pointer_parse(data: &[u8], sum: &mut u64) {
    let mut ptr = data.as_ptr();
    let end = unsafe { ptr.add(data.len()) };
    while unsafe { ptr.add(8) } <= end {
        let id = u32::from_le_bytes([
            unsafe { *ptr },
            unsafe { *ptr.add(1) },
            unsafe { *ptr.add(2) },
            unsafe { *ptr.add(3) },
        ]);
        let val = u32::from_le_bytes([
            unsafe { *ptr.add(4) },
            unsafe { *ptr.add(5) },
            unsafe { *ptr.add(6) },
            unsafe { *ptr.add(7) },
        ]);
        *sum = black_box(sum.wrapping_add(id as u64 + val as u64));
        ptr = unsafe { ptr.add(8) };
    }
}

// ============================================================================
// 2. SLICE CHUNKS (idiomatic safe Rust, no explicit bounds check per iter)
// ============================================================================
fn slice_chunks_parse(data: &[u8], sum: &mut u64) {
    for chunk in data.chunks_exact(8) {
        let id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let val = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        *sum = black_box(sum.wrapping_add(id as u64 + val as u64));
    }
}

// ============================================================================
// 3. BYTEORDER CRATE (popular, no bounds)
// ============================================================================
fn byteorder_parse(data: &[u8], sum: &mut u64) {
    use byteorder::{LittleEndian, ReadBytesExt};
    let mut cursor = std::io::Cursor::new(data);
    while (data.len() - cursor.position() as usize) >= 8 {
        let id = cursor.read_u32::<LittleEndian>().unwrap();
        let val = cursor.read_u32::<LittleEndian>().unwrap();
        *sum = black_box(sum.wrapping_add(id as u64 + val as u64));
    }
}

// ============================================================================
// 4. SCROLL CRATE (zero-copy parsing)
// ============================================================================
fn scroll_parse(data: &[u8], sum: &mut u64) {
    use scroll::{Pread, LE};
    let mut offset = 0;
    while offset + 8 <= data.len() {
        let id: u32 = data.pread_with(offset, LE).unwrap();
        let val: u32 = data.pread_with(offset + 4, LE).unwrap();
        *sum = black_box(sum.wrapping_add(id as u64 + val as u64));
        offset += 8;
    }
}

// ============================================================================
// 5. NOM PARSER (parser combinators) - using alloc feature
// ============================================================================
fn nom_parse(data: &[u8], sum: &mut u64) {
    use nom::{combinator::map, multi::many0, number::complete::le_u32, sequence::pair, IResult};
    fn parse_entry_nom(input: &[u8]) -> IResult<&[u8], Entry> {
        map(pair(le_u32, le_u32), |(id, val)| Entry { id, val })(input)
    }
    let (_, entries) = many0(parse_entry_nom)(data).unwrap();
    for e in entries {
        *sum = black_box(sum.wrapping_add(e.id as u64 + e.val as u64));
    }
}

// ============================================================================
// 6. POSTCARD (serde-based, no_std friendly) - needs derive
// ============================================================================
#[derive(serde::Deserialize)]
#[repr(C)]
struct EntrySerde {
    id: u32,
    val: u32,
}

fn postcard_parse(data: &[u8], sum: &mut u64) {
    use postcard::take_from_bytes;
    let mut bytes = data;
    while bytes.len() >= 8 {
        let (entry, rest): (EntrySerde, _) = take_from_bytes(bytes).unwrap();
        *sum = black_box(sum.wrapping_add(entry.id as u64 + entry.val as u64));
        bytes = rest;
    }
}

// ============================================================================
// 7. VAHI-BUF (this crate)
// ============================================================================
use vahi_buf::{fixed_size_parser, BoundedIter, BoundedReader};

fn vahi_bounded_iter_closure(data: &[u8], sum: &mut u64) {
    let mut iter = BoundedIter::new(data, 1024, fixed_size_parser::<Entry>(8));
    while let Some(e) = iter.next().unwrap() {
        *sum = black_box(sum.wrapping_add(e.id as u64 + e.val as u64));
    }
}

fn vahi_bounded_iter_fn(data: &[u8], sum: &mut u64) {
    let mut iter = BoundedIter::new(data, 1024, parse_entry);
    while let Some(e) = iter.next().unwrap() {
        *sum = black_box(sum.wrapping_add(e.id as u64 + e.val as u64));
    }
}

fn vahi_bounded_iter_fixed(data: &[u8], sum: &mut u64) {
    let mut iter = BoundedIter::new(data, 1024, fixed_size_parser::<Entry>(8));
    while let Some(e) = iter.next_fixed_size::<8>().unwrap() {
        *sum = black_box(sum.wrapping_add(e.id as u64 + e.val as u64));
    }
}

fn vahi_bounded_reader(data: &[u8], sum: &mut u64) {
    let mut r = BoundedReader::new(data, DATA_SIZE);
    while r.remaining() >= 8 {
        let id = r.read_u32_le().unwrap();
        let val = r.read_u32_le().unwrap();
        *sum = black_box(sum.wrapping_add(id as u64 + val as u64));
    }
}

// ============================================================================
// BENCHMARK RUNNER
// ============================================================================
fn bench<F>(name: &str, f: F, data: &[u8], baseline_ns: f64)
where
    F: Fn(&[u8], &mut u64),
{
    let mut sum = 0u64;
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        f(data, &mut sum);
    }
    let elapsed = start.elapsed();
    let ops = ITERATIONS as f64 / elapsed.as_secs_f64();
    println!(
        "{:<38} {:>10.2?}  {:>12.0} ops/s  {:>+7.1}%",
        name,
        elapsed,
        ops,
        (elapsed.as_nanos() as f64 / baseline_ns - 1.0) * 100.0
    );
}

fn get_baseline_ns(data: &[u8]) -> f64 {
    let mut sum = 0u64;
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        slice_chunks_parse(data, &mut sum);
    }
    start.elapsed().as_nanos() as f64
}

fn main() {
    // Test data: 512 entries of 8 bytes each
    let entries: Vec<Entry> = (0..512).map(|i| Entry { id: i, val: i * 2 }).collect();
    let data: Vec<u8> = entries
        .iter()
        .flat_map(|e| [e.id.to_le_bytes(), e.val.to_le_bytes()].concat())
        .collect();

    let baseline_ns = get_baseline_ns(&data);

    println!("=== Parsing 512 fixed-size entries (8 bytes each) ===");
    println!("Iterations: {}\n", ITERATIONS);
    println!(
        "{:<38} {:>12}  {:>14}  {:>8}",
        "Method", "Time", "Throughput", "vs slice"
    );
    println!("{}", "-".repeat(80));

    // Baseline: slice_chunks (idiomatic safe Rust)
    bench(
        "slice_chunks_exact (baseline)",
        slice_chunks_parse,
        &data,
        baseline_ns,
    );

    // Fastest possible: raw pointers
    bench(
        "raw_pointer (unsafe, no bounds)",
        raw_pointer_parse,
        &data,
        baseline_ns,
    );

    // Popular crates
    bench(
        "byteorder (Cursor + ReadBytesExt)",
        byteorder_parse,
        &data,
        baseline_ns,
    );
    bench("scroll (Pread)", scroll_parse, &data, baseline_ns);
    bench("nom (combinators, alloc)", nom_parse, &data, baseline_ns);
    bench("postcard (serde-based)", postcard_parse, &data, baseline_ns);

    // This crate
    bench(
        "vahi-buf: BoundedReader",
        vahi_bounded_reader,
        &data,
        baseline_ns,
    );
    bench(
        "vahi-buf: BoundedIter (closure)",
        vahi_bounded_iter_closure,
        &data,
        baseline_ns,
    );
    bench(
        "vahi-buf: BoundedIter (fn ptr)",
        vahi_bounded_iter_fn,
        &data,
        baseline_ns,
    );
    bench(
        "vahi-buf: next_fixed_size",
        vahi_bounded_iter_fixed,
        &data,
        baseline_ns,
    );

    println!("\n=== Safety & Features Matrix ===");
    println!(
        "{:<38} {:>5} {:>7} {:>9} {:>7} {:>7}",
        "Method", "Safe", "NoStd", "Bounded", "NoAlloc", "WCET"
    );
    println!("{}", "-".repeat(80));
    println!(
        "{:<38} {:>5} {:>7} {:>9} {:>7} {:>7}",
        "raw_pointer", "❌", "✅", "❌", "✅", "✅"
    );
    println!(
        "{:<38} {:>5} {:>7} {:>9} {:>7} {:>7}",
        "slice_chunks_exact", "✅", "✅", "❌", "✅", "✅"
    );
    println!(
        "{:<38} {:>5} {:>7} {:>9} {:>7} {:>7}",
        "byteorder", "✅", "✅", "❌", "✅", "✅"
    );
    println!(
        "{:<38} {:>5} {:>7} {:>9} {:>7} {:>7}",
        "scroll", "✅", "✅", "❌", "✅", "✅"
    );
    println!(
        "{:<38} {:>5} {:>7} {:>9} {:>7} {:>7}",
        "nom (combinators)", "✅", "⚠️¹", "❌", "❌", "❌"
    );
    println!(
        "{:<38} {:>5} {:>7} {:>9} {:>7} {:>7}",
        "postcard (serde)", "✅", "✅", "❌", "❌", "❌"
    );
    println!(
        "{:<38} {:>5} {:>7} {:>9} {:>7} {:>7}",
        "BoundedReader", "✅", "✅", "✅", "✅", "✅"
    );
    println!(
        "{:<38} {:>5} {:>7} {:>9} {:>7} {:>7}",
        "BoundedIter (fn ptr)", "✅", "✅", "✅", "✅", "✅"
    );
    println!(
        "{:<38} {:>5} {:>7} {:>9} {:>7} {:>7}",
        "next_fixed_size", "⚠️²", "✅", "✅", "✅", "✅"
    );

    println!("\n¹ nom needs 'alloc' feature for many0; no_std support limited");
    println!("² next_fixed_size uses unsafe with explicit SAFETY contract (caller guarantees fixed size)");
    println!("   When used with fixed_size_parser, it is memory-safe.");
}
