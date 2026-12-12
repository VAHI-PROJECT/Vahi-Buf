//! Fuzz targets for vahi-buf

#![no_main]
use libfuzzer_sys::fuzz_target;
use vahi_buf::{
    BoundedReader, ReadExactExt, BoundedReaderExt, BoundedIter, fixed_size_parser,
    len_prefixed_parser, BoundedVec, BoundedVecDyn, BitReader,
    Crc32c, Crc32, Adler32, ChecksumExt, Error,
};

#[repr(C)]
#[derive(Copy, Clone)]
struct TestEntry {
    id: u32,
    val: u16,
    flags: u16,
}

// SAFETY: TestEntry is #[repr(C)] and contains only FixedSizeParseable fields.
unsafe impl vahi_buf::FixedSizeParseable for TestEntry {}

fn byte_parser(buf: &[u8]) -> Option<(u8, &[u8])> {
    if buf.is_empty() { return None; }
    Some((buf[0], &buf[1..]))
}

fuzz_target!(|data: &[u8]| {
    // ========== BoundedReader tests ==========
    if !data.is_empty() {
        let mut reader = BoundedReader::new(data, data.len());
        
        // Basic reads
        let _ = reader.read_u8();
        let _ = reader.read_u16_le();
        let _ = reader.read_u16_be();
        let _ = reader.read_u32_le();
        let _ = reader.read_u32_be();
        let _ = reader.read_u64_le();
        let _ = reader.read_u64_be();
        
        // Signed reads
        let _ = reader.read_i8();
        let _ = reader.read_i16_le();
        let _ = reader.read_i16_be();
        let _ = reader.read_i32_le();
        let _ = reader.read_i32_be();
        let _ = reader.read_i64_le();
        let _ = reader.read_i64_be();
        
        // Float reads
        let _ = reader.read_f32_le();
        let _ = reader.read_f32_be();
        let _ = reader.read_f64_le();
        let _ = reader.read_f64_be();
        
        // Varints
        let _ = reader.read_leb128_u64();
        let _ = reader.read_leb128_i64();
        let _ = reader.read_leb128_i32();
        let _ = reader.read_zigzag_i64();
        let _ = reader.read_zigzag_i32();
        
        // Strings
        let _ = reader.read_cstr(256);
        let _ = reader.read_cstr_lossy(256);
        let _ = reader.read_utf8_len_prefixed(256);
        
        // Length-prefixed
        let _ = reader.read_len_prefixed(1024);
        
        // Exact reads
        let mut buf = [0u8; 32];
        let _ = reader.read_exact(&mut buf);
        let _ = reader.read_exact_bounded(&mut buf);
        let _ = reader.read_all_remaining();
        
        // Sub-reader
        if let Ok(mut sub) = reader.with_limit(16) {
            let _ = sub.read_u32_le();
        }
        
        // Mark/reset
        let mark = reader.mark();
        let _ = reader.read_u32_le();
        let _ = reader.reset_to_mark(mark);
        
        // Advance/rewind
        let _ = reader.advance(4);
        let _ = reader.rewind(4);
        
        // Batch reads
        if data.len() >= 32 {
            let mut reader2 = BoundedReader::new(data, data.len());
            let mut out_u32 = [0u32; 4];
            let _ = reader2.read_u32_le_many(4, &mut out_u32);
            
            let mut reader3 = BoundedReader::new(data, data.len());
            let mut out_u64 = [0u64; 2];
            let _ = reader3.read_u64_le_many(2, &mut out_u64);
            
            let mut reader4 = BoundedReader::new(data, data.len());
            let mut out_u16 = [0u16; 8];
            let _ = reader4.read_u16_le_many(8, &mut out_u16);
        }
        
        // Pascal string
        let _ = reader.read_pascal_string(256);
        
        // UTF-8 reads
        let _ = reader.read_utf8(4, 256);
        
        // C string lossy
        let _ = reader.read_cstr_lossy(256);
    }
    
    // ========== BoundedIter tests ==========
    if !data.is_empty() {
        // General iterator
        let mut iter = BoundedIter::new(data, 100, byte_parser);
        while iter.next().unwrap().is_some() {}
        
        // Fixed-size parser
        #[repr(C)]
        #[derive(Copy, Clone)]
        struct TestEntry {
            id: u32,
            val: u16,
            flags: u16,
        }
        
        if data.len() % 8 == 0 && data.len() >= 8 {
            let parser = fixed_size_parser::<TestEntry>(8);
            let mut iter = BoundedIter::new(data, 1000, parser);
            while iter.next().unwrap().is_some() {}
        }
        
        // Fixed-size fast path
        if data.len() >= 8 {
            let parser = fixed_size_parser::<u64>(8);
            let mut iter = BoundedIter::new(data, 1000, parser);
            while iter.next_fixed_size::<8>().unwrap().is_some() {}
        }
        
        // Batch fixed-size reads
        if data.len() >= 16 {
            let parser = fixed_size_parser::<u64>(8);
            let mut iter = BoundedIter::new(data, 1000, parser);
            let mut out = [0u64; 4];
            while let Ok(count) = iter.next_fixed_size_many::<8>(&mut out) {
                if count == 0 { break; }
            }
        }
        
        // Length-prefixed parser
        let parser = len_prefixed_parser(1024, |p| Some(p.to_vec()));
        let mut iter = BoundedIter::new(data, 100, parser);
        while iter.next().unwrap().is_some() {}
        
        // next_parsed
        let mut iter = BoundedIter::new(data, 100, |buf| {
            if buf.len() < 4 { return None; }
            let len = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
            if len > buf.len() - 4 { return None; }
            let payload = &buf[4..4+len];
            let remaining = &buf[4+len..];
            Some((payload.to_vec(), remaining))
        });
        while iter.next_parsed(|buf| {
            if buf.len() < 4 { return Err(Error::UnexpectedEof); }
            let len = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
            if len > buf.len() - 4 { return Err(Error::InvalidFormat); }
            let payload = &buf[4..4+len];
            let remaining = &buf[4+len..];
            Ok(Some((payload.to_vec(), remaining)))
        }).unwrap().is_some() {}
        
        // Iterator adapters
        let iter = BoundedIter::new(data, 100, byte_parser);
        let _ = iter.take(10);
        
        let iter2 = BoundedIter::new(data, 100, byte_parser);
        let _ = iter2.map(|x| x as u32);
        
        let iter3 = BoundedIter::new(data, 100, byte_parser);
        let _ = iter3.filter_map(|x| if x % 2 == 0 { Some(x as u32) } else { None });
        
        let iter4 = BoundedIter::new(data, 100, byte_parser);
        let _ = iter4.enumerate();
        
        // Peek
        let mut iter5 = BoundedIter::new(data, 100, byte_parser);
        let _ = iter5.peek();
        
        // Skip
        let mut iter6 = BoundedIter::new(data, 100, byte_parser);
        let _ = iter6.skip(5);
    }
    
    // ========== BoundedVec tests ==========
    if !data.is_empty() {
        let mut v = vahi_bounded_io::BoundedVec::<u8, 128>::new();
        for &byte in data {
            let _ = v.try_push(byte);
        }
        let _ = v.pop();
        let _ = v.try_push(0xFF);
        
        let _ = v.get(0);
        if let Some(x) = v.get_mut(0) { *x = 0xFF; }
        
        // Insert/remove
        let mut v2 = vahi_bounded_io::BoundedVec::<u8, 32>::new();
        v2.try_extend(data.iter().copied()).ok();
        if v2.len() > 0 { let _ = v2.remove(0); }
        if v2.len() > 0 { let _ = v2.try_insert(0, 0xFF); }
        
        // Retain
        let mut v3 = vahi_bounded_io::BoundedVec::<u8, 64>::new();
        v3.try_extend(data.iter().copied()).ok();
        v3.retain(|&x| x % 2 == 0);
        
        // Sort (requires alloc feature)
        #[cfg(feature = "alloc")]
        {
            let mut v4 = vahi_bounded_io::BoundedVec::<u8, 64>::new();
            v4.try_extend(data.iter().copied()).ok();
            v4.sort();
            v4.sort_by(|a, b| b.cmp(a));
            v4.sort_by_key(|&x| x % 10);
        }
        
        // Dedup
        let mut v5 = vahi_bounded_io::BoundedVec::<u8, 64>::new();
        v5.try_extend(data.iter().copied()).ok();
        v5.dedup();
        
        // Drain
        if data.len() >= 4 {
            let mut v6 = vahi_bounded_io::BoundedVec::<u8, 32>::new();
            v6.try_extend(data.iter().copied()).ok();
            let mid = data.len() / 2;
            let _drained: Vec<u8> = v6.drain(1..mid).collect();
        }
        
        // Append
        if data.len() >= 8 {
            let mut a = vahi_bounded_io::BoundedVec::<u8, 32>::new();
            a.try_extend(data[..4].iter().copied()).ok();
            let mut b = vahi_bounded_io::BoundedVec::<u8, 32>::new();
            b.try_extend(data[4..].iter().copied()).ok();
            let _ = a.append(&mut b);
        }
        
        // Binary search
        #[cfg(feature = "alloc")]
        {
            let mut v = vahi_bounded_io::BoundedVec::<u8, 64>::new();
            v.try_extend(data.iter().copied()).ok();
            if !v.is_empty() {
                v.sort();
                let _ = v.binary_search(&v[0]);
                let _ = v.partition_point(|&x| x < 128);
            }
        }
    }
    
    // ========== BitReader tests ==========
    if !data.is_empty() {
        let mut reader = BitReader::new(data, data.len() * 8);
        let _ = reader.read_bit();
        let _ = reader.read_bit();
        let _ = reader.read_bits(3);
        let _ = reader.read_bits(5);
        let _ = reader.read_bits(8);
        let _ = reader.read_bits(16);
        let _ = reader.read_bits(64);
        
        let _ = reader.read_bits_u32(24);
        let _ = reader.read_bits_u16(16);
        let _ = reader.read_bits_u8(8);
        
        let mut reader2 = BitReader::new(data, data.len() * 8);
        let _ = reader2.read_bits_le(1);
        let _ = reader2.read_bits_le(8);
        let _ = reader2.read_bits_le(16);
        let _ = reader2.read_bits_le(32);
        
        reader.byte_align();
        let _ = reader.read_bits(8);
        
        let _ = reader.remaining_bits();
        let _ = reader.consumed_bits();
        let _ = reader.is_exhausted();
        
        // from_reader
        use vahi_bounded_io::BoundedReader;
        let base = BoundedReader::new(data, data.len());
        let _ = BitReader::from_reader(base);
    }
    
    // ========== Checksum tests ==========
    if !data.is_empty() {
        let mut crc32c = Crc32c::new();
        crc32c.update(data);
        let _ = crc32c.finalize();
        
        let mut crc32 = Crc32::new();
        crc32.update(data);
        let _ = crc32.finalize();
        
        let mut adler = Adler32::new();
        adler.update(data);
        let _ = adler.finalize();
        
        // BoundedReader checksum integration
        if data.len() >= 4 {
            let mut reader = BoundedReader::new(data, data.len());
            let _ = reader.crc32c(4);
            let _ = reader.verify_crc32c(4, 0x12345678);
            let _ = reader.crc32(4);
            let _ = reader.verify_crc32(4, 0x12345678);
            let _ = reader.adler32(4);
            let _ = reader.verify_adler32(4, 0x12345678);
        }
        
        // Adler32 test vector
        let mut adler = Adler32::new();
        adler.update(b"123456789");
        let _ = adler.finalize(); // 0x091E01DE
        
        // CRC32 test vector
        let mut crc = Crc32::new();
        crc.update(b"123456789");
        let _ = crc.finalize(); // 0xCBF43926
        
        // CRC32C test vector
        let mut crc32c = Crc32c::new();
        crc32c.update(b"123456789");
        let _ = crc32c.finalize(); // 0xE3069283
    }
    
    // ========== Signed LEB128 tests ==========
    if !data.is_empty() {
        let mut reader = BoundedReader::new(data, data.len());
        let _ = reader.read_leb128_i64();
        let _ = reader.read_leb128_i32();
    }
    
    // ========== BitReader tests ==========
    if !data.is_empty() {
        let mut reader = BitReader::new(data, data.len() * 8);
        let _ = reader.read_bit();
        let _ = reader.read_bit();
        let _ = reader.read_bits(3);
        let _ = reader.read_bits(5);
        let _ = reader.read_bits(8);
        let _ = reader.read_bits(16);
        let _ = reader.read_bits(64);
        
        let _ = reader.read_bits_u32(24);
        let _ = reader.read_bits_u16(16);
        let _ = reader.read_bits_u8(8);
        
        let mut reader2 = BitReader::new(data, data.len() * 8);
        let _ = reader2.read_bits_le(1);
        let _ = reader2.read_bits_le(8);
        let _ = reader2.read_bits_le(16);
        let _ = reader2.read_bits_le(32);
        
        reader.byte_align();
        let _ = reader.read_bits(8);
        
        let _ = reader.remaining_bits();
        let _ = reader.consumed_bits();
        let _ = reader.is_exhausted();
        
        // from_reader
        use vahi_bounded_io::BoundedReader;
        let base = BoundedReader::new(data, data.len());
        let _ = BitReader::from_reader(base);
    }
    
    // ========== Checksum tests ==========
    if !data.is_empty() {
        let mut crc32c = Crc32c::new();
        crc32c.update(data);
        let _ = crc32c.finalize();
        
        let mut crc32 = Crc32::new();
        crc32.update(data);
        let _ = crc32.finalize();
        
        let mut adler = Adler32::new();
        adler.update(data);
        let _ = adler.finalize();
        
        // BoundedReader checksum integration
        if data.len() >= 4 {
            let mut reader = BoundedReader::new(data, data.len());
            let _ = reader.crc32c(4);
            let _ = reader.verify_crc32c(4, 0x12345678);
            let _ = reader.crc32(4);
            let _ = reader.verify_crc32(4, 0x12345678);
            let _ = reader.adler32(4);
            let _ = reader.verify_adler32(4, 0x12345678);
        }
        
        // Adler32 test vector
        let mut adler = Adler32::new();
        adler.update(b"123456789");
        let _ = adler.finalize(); // 0x091E01DE
        
        // CRC32 test vector
        let mut crc = Crc32::new();
        crc.update(b"123456789");
        let _ = crc.finalize(); // 0xCBF43926
        
        // CRC32C test vector
        let mut crc32c = Crc32c::new();
        crc32c.update(b"123456789");
        let _ = crc32c.finalize(); // 0xE3069283
    }
    
    // ========== Signed LEB128 tests ==========
    if !data.is_empty() {
        let mut reader = BoundedReader::new(data, data.len());
        let _ = reader.read_leb128_i64();
        let _ = reader.read_leb128_i32();
    }
});