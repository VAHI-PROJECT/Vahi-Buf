use std::hint::black_box;
use std::time::Instant;
use vahi_buf::{fixed_size_parser, BoundedIter, BoundedReader, BoundedVec, ReadExactExt, FixedSizeParseable};

const ITERATIONS: usize = 50_000;
const DATA_SIZE: usize = 4096;

#[repr(C)]
#[derive(Copy, Clone)]
struct Entry {
    id: u32,
    val: u32,
}

// SAFETY: Entry is #[repr(C)] and contains only u32 fields (which are FixedSizeParseable).
unsafe impl FixedSizeParseable for Entry {}

fn parse_entry(buf: &[u8]) -> Option<(Entry, &[u8])> {
    if buf.len() < 8 {
        return None;
    }
    let id = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    let val = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
    Some((Entry { id, val }, &buf[8..]))
}

fn main() {
    // Test data: u32 length + payload repeated
    let mut data = Vec::with_capacity(DATA_SIZE);
    for i in 0..(DATA_SIZE / 8) {
        data.extend_from_slice(&(8u32).to_le_bytes());
        data.extend_from_slice(&[i as u8; 8]);
    }
    data.truncate(DATA_SIZE);

    let mut buf = vec![0u8; 256];

    // --- BoundedReader vs manual slicing ---
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        let mut r = BoundedReader::new(&data, DATA_SIZE);
        let mut _sum = 0u64;
        while r.remaining() >= 4 {
            let len = r.read_u32_le().unwrap() as usize;
            if len > r.remaining() {
                break;
            }
            if len > buf.len() {
                break;
            }
            r.read_exact_bounded(&mut buf[..len]).unwrap();
            _sum = black_box(_sum.wrapping_add(buf[..len].iter().map(|&b| b as u64).sum::<u64>()));
        }
    }
    let br_time = start.elapsed();

    let start = Instant::now();
    for _ in 0..ITERATIONS {
        let mut offset = 0;
        let mut _sum = 0u64;
        while offset + 4 <= DATA_SIZE {
            let len = u32::from_le_bytes([
                data[offset],
                data[offset + 1],
                data[offset + 2],
                data[offset + 3],
            ]) as usize;
            offset += 4;
            if offset + len > DATA_SIZE {
                break;
            }
            _sum = black_box(
                _sum.wrapping_add(
                    data[offset..offset + len]
                        .iter()
                        .map(|&b| b as u64)
                        .sum::<u64>(),
                ),
            );
            offset += len;
        }
    }
    let manual_time = start.elapsed();

    // --- BoundedIter: various approaches ---
    let entries: Vec<Entry> = (0..512).map(|i| Entry { id: i, val: i * 2 }).collect();
    let entry_bytes: Vec<u8> = entries
        .iter()
        .flat_map(|e| [e.id.to_le_bytes(), e.val.to_le_bytes()].concat())
        .collect();

    // 1. BoundedIter with closure (original)
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        let mut iter = BoundedIter::new(&entry_bytes, 1024, fixed_size_parser::<Entry>(8));
        let mut _sum = 0u64;
        while let Some(e) = iter.next().unwrap() {
            _sum = black_box(_sum.wrapping_add(e.id as u64 + e.val as u64));
        }
    }
    let bi_closure_time = start.elapsed();

    // 2. BoundedIter with function pointer
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        let mut iter = BoundedIter::new(&entry_bytes, 1024, parse_entry);
        let mut _sum = 0u64;
        while let Some(e) = iter.next().unwrap() {
            _sum = black_box(_sum.wrapping_add(e.id as u64 + e.val as u64));
        }
    }
    let bi_fn_time = start.elapsed();

    // 3. NEW: BoundedIter with next_fixed_size (fast path)
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        let mut iter = BoundedIter::new(&entry_bytes, 1024, fixed_size_parser::<Entry>(8));
        let mut _sum = 0u64;
        while let Some(e) = iter.next_fixed_size::<8>().unwrap() {
            _sum = black_box(_sum.wrapping_add(e.id as u64 + e.val as u64));
        }
    }
    let bi_fixed_time = start.elapsed();

    // 4. Manual loop (inline)
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        let mut _sum = 0u64;
        for chunk in entry_bytes.chunks(8) {
            if chunk.len() < 8 {
                break;
            }
            let id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let val = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            _sum = black_box(_sum.wrapping_add(id as u64 + val as u64));
        }
    }
    let manual_iter_time = start.elapsed();

    // 5. Manual loop with function call per iteration (fairer comparison)
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        let mut _sum = 0u64;
        let mut offset = 0;
        while offset + 8 <= entry_bytes.len() {
            let e = parse_entry(&entry_bytes[offset..]).unwrap().0;
            _sum = black_box(_sum.wrapping_add(e.id as u64 + e.val as u64));
            offset += 8;
        }
    }
    let manual_fn_time = start.elapsed();

    // --- BoundedVec push vs Vec push ---
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        let mut v = BoundedVec::<u32, 1024>::new();
        for i in 0..500 {
            v.try_push(i).unwrap();
        }
        black_box(&v);
    }
    let bv_time = start.elapsed();

    let start = Instant::now();
    for _ in 0..ITERATIONS {
        let mut v = Vec::with_capacity(1024);
        for i in 0..500 {
            v.push(i);
        }
        black_box(&v);
    }
    let vec_time = start.elapsed();

    println!("=== BoundedReader (length-prefixed, 50k iters, release) ===");
    println!(
        "BoundedReader: {:.2?} ({:.0} ops/sec)",
        br_time,
        ITERATIONS as f64 / br_time.as_secs_f64()
    );
    println!(
        "Manual slice:  {:.2?} ({:.0} ops/sec)",
        manual_time,
        ITERATIONS as f64 / manual_time.as_secs_f64()
    );
    println!(
        "Overhead:      {:.1}%",
        (br_time.as_nanos() as f64 / manual_time.as_nanos() as f64 - 1.0) * 100.0
    );

    println!("\n=== BoundedIter (fixed-size, 512 entries x 50k iters) ===");
    println!(
        "BoundedIter (closure):        {:.2?} ({:.0} ops/sec)",
        bi_closure_time,
        ITERATIONS as f64 / bi_closure_time.as_secs_f64()
    );
    println!(
        "BoundedIter (fn pointer):     {:.2?} ({:.0} ops/sec)",
        bi_fn_time,
        ITERATIONS as f64 / bi_fn_time.as_secs_f64()
    );
    println!(
        "BoundedIter (next_fixed_size):{:.2?} ({:.0} ops/sec)",
        bi_fixed_time,
        ITERATIONS as f64 / bi_fixed_time.as_secs_f64()
    );
    println!(
        "Manual loop (inline):         {:.2?} ({:.0} ops/sec)",
        manual_iter_time,
        ITERATIONS as f64 / manual_iter_time.as_secs_f64()
    );
    println!(
        "Manual loop (fn call):        {:.2?} ({:.0} ops/sec)",
        manual_fn_time,
        ITERATIONS as f64 / manual_fn_time.as_secs_f64()
    );
    println!("--- Speedups vs fn-pointer baseline ---");
    println!(
        "closure vs fn:                {:.1}% {}",
        (bi_closure_time.as_nanos() as f64 / bi_fn_time.as_nanos() as f64 - 1.0) * 100.0,
        if bi_closure_time < bi_fn_time {
            "(faster)"
        } else {
            "(slower)"
        }
    );
    println!(
        "next_fixed_size vs fn:        {:.1}% {}",
        (bi_fixed_time.as_nanos() as f64 / bi_fn_time.as_nanos() as f64 - 1.0) * 100.0,
        if bi_fixed_time < bi_fn_time {
            "(faster)"
        } else {
            "(slower)"
        }
    );
    println!(
        "next_fixed_size vs manual fn: {:.1}% {}",
        (bi_fixed_time.as_nanos() as f64 / manual_fn_time.as_nanos() as f64 - 1.0) * 100.0,
        if bi_fixed_time < manual_fn_time {
            "(faster)"
        } else {
            "(slower)"
        }
    );

    println!("\n=== BoundedVec push (500 pushes x 50k iters) ===");
    println!(
        "BoundedVec:    {:.2?} ({:.0} ops/sec)",
        bv_time,
        ITERATIONS as f64 / bv_time.as_secs_f64()
    );
    println!(
        "Vec:           {:.2?} ({:.0} ops/sec)",
        vec_time,
        ITERATIONS as f64 / vec_time.as_secs_f64()
    );
    println!(
        "Overhead:      {:.1}%",
        (bv_time.as_nanos() as f64 / vec_time.as_nanos() as f64 - 1.0) * 100.0
    );
}
