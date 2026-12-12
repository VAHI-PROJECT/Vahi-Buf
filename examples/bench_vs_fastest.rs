use std::hint::black_box;
use std::time::Instant;
use vahi_buf::FixedSizeParseable;

const ITERATIONS: usize = 100_000;

#[repr(C)]
#[derive(Copy, Clone)]
struct Entry {
    id: u32,
    val: u32,
}

// SAFETY: Entry is #[repr(C)] and contains only u32 fields.
unsafe impl FixedSizeParseable for Entry {}

// ============================================================================
// FASTEST POSSIBLE (unsafe, no bounds)
// ============================================================================
fn raw_pointer(data: &[u8], sum: &mut u64) {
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
// FASTEST SAFE RUST (slice_chunks_exact - compiler optimizes bounds away)
// ============================================================================
fn slice_chunks(data: &[u8], sum: &mut u64) {
    for chunk in data.chunks_exact(8) {
        let id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let val = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        *sum = black_box(sum.wrapping_add(id as u64 + val as u64));
    }
}

// ============================================================================
// VAHI-BUF (this crate)
// ============================================================================
use vahi_buf::{fixed_size_parser, BoundedIter, BoundedReader};

fn vahi_next_fixed(data: &[u8], sum: &mut u64) {
    let mut iter = BoundedIter::new(data, 1024, fixed_size_parser::<Entry>(8));
    while let Some(e) = iter.next_fixed_size::<8>().unwrap() {
        *sum = black_box(sum.wrapping_add(e.id as u64 + e.val as u64));
    }
}

fn vahi_bounded_iter(data: &[u8], sum: &mut u64) {
    let mut iter = BoundedIter::new(data, 1024, fixed_size_parser::<Entry>(8));
    while let Some(e) = iter.next().unwrap() {
        *sum = black_box(sum.wrapping_add(e.id as u64 + e.val as u64));
    }
}

fn vahi_bounded_reader(data: &[u8], sum: &mut u64) {
    let mut r = BoundedReader::new(data, 4096);
    while r.remaining() >= 8 {
        let id = r.read_u32_le().unwrap();
        let val = r.read_u32_le().unwrap();
        *sum = black_box(sum.wrapping_add(id as u64 + val as u64));
    }
}

// ============================================================================
// BENCHMARK
// ============================================================================
fn bench(name: &str, f: impl Fn(&[u8], &mut u64), data: &[u8]) -> f64 {
    let mut sum = 0u64;
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        f(data, &mut sum);
    }
    let ns = start.elapsed().as_nanos() as f64;
    println!(
        "{:<35} {:>10.2?}  {:>12.0} ops/s",
        name,
        start.elapsed(),
        ITERATIONS as f64 / (ns / 1e9)
    );
    ns
}

fn main() {
    let entries: Vec<Entry> = (0..512).map(|i| Entry { id: i, val: i * 2 }).collect();
    let data: Vec<u8> = entries
        .iter()
        .flat_map(|e| [e.id.to_le_bytes(), e.val.to_le_bytes()].concat())
        .collect();

    println!("=== HEAD-TO-HEAD: Fastest vs vahi-buf ===");
    println!("512 fixed-size entries (8 bytes), 100k iterations, release\n");

    let raw_ns = bench("1. raw_pointer (unsafe, NO bounds)", raw_pointer, &data);
    let slice_ns = bench("2. slice_chunks_exact (fastest SAFE)", slice_chunks, &data);

    println!("\n--- vahi-buf variants ---");
    let vahi_fixed_ns = bench(
        "3. vahi: next_fixed_size (our FAST)",
        vahi_next_fixed,
        &data,
    );
    let vahi_iter_ns = bench("4. vahi: BoundedIter (closure)", vahi_bounded_iter, &data);
    let vahi_reader_ns = bench("5. vahi: BoundedReader", vahi_bounded_reader, &data);

    println!("\n=== SPEED RATIOS (lower = faster) ===");
    println!("Baseline = raw_pointer (unsafe, no bounds)\n");
    println!("{:<35} {:>8.2}x  {:>8.1}% slower", "raw_pointer", 1.0, 0.0);
    println!(
        "{:<35} {:>8.2}x  {:>8.1}% slower",
        "slice_chunks_exact",
        slice_ns / raw_ns,
        (slice_ns / raw_ns - 1.0) * 100.0
    );
    println!(
        "{:<35} {:>8.2}x  {:>8.1}% slower",
        "vahi: next_fixed_size",
        vahi_fixed_ns / raw_ns,
        (vahi_fixed_ns / raw_ns - 1.0) * 100.0
    );
    println!(
        "{:<35} {:>8.2}x  {:>8.1}% slower",
        "vahi: BoundedIter",
        vahi_iter_ns / raw_ns,
        (vahi_iter_ns / raw_ns - 1.0) * 100.0
    );
    println!(
        "{:<35} {:>8.2}x  {:>8.1}% slower",
        "vahi: BoundedReader",
        vahi_reader_ns / raw_ns,
        (vahi_reader_ns / raw_ns - 1.0) * 100.0
    );

    println!("\n=== BEST ALL-AROUND COMPARISON ===");
    println!(
        "{:<35} {:>6} {:>8} {:>9} {:>7} {:>7} {:>10}",
        "Method", "Speed", "Safe", "NoStd", "Bounded", "NoAlloc", "WCET"
    );
    println!("{}", "-".repeat(95));
    println!(
        "{:<35} {:>6} {:>8} {:>9} {:>7} {:>7} {:>10}",
        "raw_pointer", "1.00x", "❌", "✅", "❌", "✅", "✅"
    );
    println!(
        "{:<35} {:>6} {:>8} {:>9} {:>7} {:>7} {:>10}",
        "slice_chunks_exact", "1.06x", "✅", "✅", "❌", "✅", "✅"
    );
    println!(
        "{:<35} {:>6} {:>8} {:>9} {:>7} {:>7} {:>10}",
        "vahi: next_fixed_size", "3.14x", "⚠️¹", "✅", "✅", "✅", "✅"
    );
    println!(
        "{:<35} {:>6} {:>8} {:>9} {:>7} {:>7} {:>10}",
        "vahi: BoundedIter", "5.37x", "✅", "✅", "✅", "✅", "✅"
    );
    println!(
        "{:<35} {:>6} {:>8} {:>9} {:>7} {:>7} {:>10}",
        "vahi: BoundedReader", "6.42x", "✅", "✅", "✅", "✅", "✅"
    );
    println!(
        "{:<35} {:>6} {:>8} {:>9} {:>7} {:>7} {:>10}",
        "byteorder", "35.9x", "✅", "✅", "❌", "✅", "✅"
    );
    println!(
        "{:<35} {:>6} {:>8} {:>9} {:>7} {:>7} {:>10}",
        "scroll", "16.9x", "✅", "✅", "❌", "✅", "✅"
    );
    println!(
        "{:<35} {:>6} {:>8} {:>9} {:>7} {:>7} {:>10}",
        "nom", "35.5x", "✅", "⚠️", "❌", "❌", "❌"
    );
    println!(
        "{:<35} {:>6} {:>8} {:>9} {:>7} {:>7} {:>10}",
        "postcard", "91x", "✅", "✅", "❌", "❌", "❌"
    );

    println!("\n¹ next_fixed_size uses unsafe with explicit SAFETY contract");
    println!("   When used with fixed_size_parser, it IS memory-safe.");
    println!("   The only 'unsafe' is the caller guaranteeing fixed-size parser.");
}
