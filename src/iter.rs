//! Bounded iteration over untrusted input.

use crate::{Error, IntoBoundedError, Result};
use core::marker::PhantomData;

/// State snapshot of a bounded iterator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IterState {
    /// Total items yielded so far.
    pub yielded: usize,
    /// Total bytes consumed from the input.
    pub consumed: usize,
    /// Whether the iterator has been exhausted (hit bound or end).
    pub exhausted: bool,
}

/// A bounded iterator that parses items from a byte slice with a hard limit.
///
/// The iterator takes a parser function `F` that receives the remaining bytes
/// and returns `Option<(Item, &[u8])>` where the second element is the
/// unparsed remainder. The iterator enforces `max_items` and tracks consumption.
///
/// # Example
///
/// ```rust
/// use vahi_buf::{BoundedIter, limits};
///
/// // Parse items with hard limit
/// let data = b"item1\0item2\0item3\0";
/// let mut iter = BoundedIter::new(data, limits::MAX_ITEMS_DEFAULT, |buf| {
///     let null = buf.iter().position(|&b| b == 0)?;
///     let name = core::str::from_utf8(&buf[..null]).ok()?;
///     Some((name, &buf[null + 1..]))
/// });
///
/// let mut entries = Vec::new();
/// while let Some(entry) = iter.next().unwrap() {
///     entries.push(entry);
/// }
/// assert_eq!(entries, vec!["item1", "item2", "item3"]);
/// ```
#[derive(Debug)]
pub struct BoundedIter<'a, T, F> {
    buf: &'a [u8],
    max_items: usize,
    yielded: usize,
    consumed: usize,
    parser: F,
    _marker: PhantomData<T>,
}

impl<'a, T, F> BoundedIter<'a, T, F>
where
    F: Fn(&'a [u8]) -> Option<(T, &'a [u8])>,
{
    /// Create a new bounded iterator.
    ///
    /// `max_items` is the hard limit on items yielded. `parser` receives the
    /// remaining buffer and returns `Some((item, remainder))` or `None` if
    /// parsing fails or input is exhausted.
    #[inline]
    pub fn new(buf: &'a [u8], max_items: usize, parser: F) -> Self {
        Self {
            buf,
            max_items,
            yielded: 0,
            consumed: 0,
            parser,
            _marker: PhantomData,
        }
    }

    /// Create with a default limit from `limits`.
    #[inline]
    pub fn with_default_limit(buf: &'a [u8], parser: F) -> Self
    where
        T: 'static,
    {
        Self::new(buf, crate::limits::MAX_ITEMS_DEFAULT, parser)
    }

    /// Get the current iterator state.
    #[inline]
    pub fn state(&self) -> IterState {
        IterState {
            yielded: self.yielded,
            consumed: self.consumed,
            exhausted: self.yielded >= self.max_items || self.consumed >= self.buf.len(),
        }
    }

    /// Maximum items this iterator will yield.
    #[inline]
    pub fn max_items(&self) -> usize {
        self.max_items
    }

    /// Items yielded so far.
    #[inline]
    pub fn yielded(&self) -> usize {
        self.yielded
    }

    /// Bytes consumed from the input.
    #[inline]
    pub fn consumed(&self) -> usize {
        self.consumed
    }

    /// Remaining items that can be yielded.
    #[inline]
    pub fn remaining_items(&self) -> usize {
        self.max_items.saturating_sub(self.yielded)
    }

    /// Check if the iterator is exhausted.
    #[inline]
    pub fn is_exhausted(&self) -> bool {
        self.yielded >= self.max_items || self.consumed >= self.buf.len()
    }

    /// Get the next item, returning `Ok(Some(item))`, `Ok(None)` if exhausted,
    /// or `Err` if the parser fails.
    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn next(&mut self) -> Result<Option<T>> {
        // Hoist invariant bounds for better optimization
        let max_items = self.max_items;
        let buf_len = self.buf.len();

        // Fused exhaustion check: single branch instead of two
        if self.yielded >= max_items || self.consumed >= buf_len {
            return Ok(None);
        }

        let remaining = &self.buf[self.consumed..];
        let result: Option<(T, &[u8])> = (self.parser)(remaining);
        match result {
            Some((item, new_remaining)) => {
                let new_remaining: &[u8] = new_remaining;
                // consumed_now <= remaining.len() by parser contract
                // self.consumed + remaining.len() <= buf_len by loop invariant
                // => self.consumed + consumed_now <= buf_len (no overflow possible)
                let consumed_now = remaining.len().saturating_sub(new_remaining.len());
                self.consumed += consumed_now;
                // yielded < max_items guaranteed by check above
                self.yielded += 1;
                Ok(Some(item))
            }
            None => Ok(None),
        }
    }

    /// Fast path for fixed-size parsers (e.g., `fixed_size_parser`).
    ///
    /// Avoids slice length arithmetic and overflow checks when the element size
    /// is known at compile time. The parser must return items of exactly `size` bytes.
    ///
    /// # Safety
    ///
    /// The caller must ensure the parser actually consumes exactly `size` bytes per item.
    /// Using this with a variable-size parser will produce incorrect consumption tracking.
    #[inline]
    pub fn next_fixed_size<const SIZE: usize>(&mut self) -> Result<Option<T>>
    where
        T: Copy,
    {
        let max_items = self.max_items;
        let buf_len = self.buf.len();

        if self.yielded >= max_items || self.consumed + SIZE > buf_len {
            return Ok(None);
        }

        // SAFETY: Caller guarantees parser consumes exactly SIZE bytes.
        // We checked `self.consumed + SIZE <= buf_len`, so the read is in bounds.
        // `T: Copy` means no ownership semantics; `read_unaligned` is valid.
        let ptr = unsafe { self.buf.as_ptr().add(self.consumed) };
        // SAFETY: `ptr` is valid for `SIZE` bytes (bounds checked above).
        // `T: Copy` means no ownership semantics; `read_unaligned` is valid.
        let item = unsafe { core::ptr::read_unaligned(ptr as *const T) };

        self.consumed += SIZE;
        self.yielded += 1;
        Ok(Some(item))
    }

    /// Fast path for reading multiple fixed-size items at once.
    ///
    /// Reads up to `count` items into `out`, returns actual number read.
    /// Avoids per-item bounds checks.
    #[inline]
    pub fn next_fixed_size_many<const SIZE: usize>(&mut self, out: &mut [T]) -> Result<usize>
    where
        T: Copy,
    {
        let buf_len = self.buf.len();
        let available = self.remaining_items();
        let bytes_available = buf_len - self.consumed;
        let max_by_bytes = bytes_available / SIZE;
        let count = out.len().min(available).min(max_by_bytes);

        if count == 0 {
            return Ok(0);
        }

        // SAFETY: We checked bounds, so reading `count * SIZE` bytes is valid
        let src = unsafe { self.buf.as_ptr().add(self.consumed) };
        for (i, slot) in out.iter_mut().enumerate().take(count) {
            // SAFETY: We checked bounds, so reading `SIZE` bytes is valid
            // `T: Copy` means no ownership semantics; `read_unaligned` is valid
            let item = unsafe { core::ptr::read_unaligned(src.add(i * SIZE) as *const T) };
            *slot = item;
        }

        self.consumed += count * SIZE;
        self.yielded += count;
        Ok(count)
    }

    /// Get the next item using a fallible parser, converting errors via `IntoBoundedError`.
    ///
    /// This uses a separate parser function instead of `self.parser` to allow fallible parsing.
    pub fn next_parsed<G, E>(&mut self, parser: G) -> Result<Option<T>>
    where
        G: Fn(&'a [u8]) -> core::result::Result<Option<(T, &'a [u8])>, E>,
        E: IntoBoundedError,
    {
        if self.is_exhausted() {
            return Ok(None);
        }

        let remaining = &self.buf[self.consumed..];
        let parsed = parser(remaining).map_err(IntoBoundedError::into_bounded_error)?;
        let Some((item, new_remaining)) = parsed else {
            return Ok(None);
        };
        let consumed_now = remaining.len().saturating_sub(new_remaining.len());
        self.consumed = self
            .consumed
            .checked_add(consumed_now)
            .ok_or(Error::Overflow)?;
        self.yielded += 1;
        Ok(Some(item))
    }

    /// Collect all remaining items into a vector (bounded by `max_items`).
    #[cfg(feature = "alloc")]
    pub fn collect_all(&mut self) -> Result<alloc::vec::Vec<T>> {
        let mut vec = alloc::vec::Vec::with_capacity(self.remaining_items().min(256));
        while let Some(item) = self.next()? {
            vec.push(item);
        }
        Ok(vec)
    }

    /// Skip `n` items without collecting.
    pub fn skip(&mut self, n: usize) -> Result<usize> {
        let mut skipped = 0;
        for _ in 0..n {
            if self.next()?.is_none() {
                break;
            }
            skipped += 1;
        }
        Ok(skipped)
    }

    /// Skip `n` items and return a new iterator positioned after the skipped items.
    ///
    /// This is more efficient than calling `skip(n)` then continuing, as it avoids
    /// the per-item `Result` overhead and returns an iterator that can be used directly.
    ///
    /// # Example
    /// ```rust
    /// use vahi_buf::BoundedIter;
    ///
    /// let data = [1u8, 2, 3, 4, 5];
    /// let iter = BoundedIter::new(&data, 10, |buf| {
    ///     if buf.is_empty() { return None; }
    ///     Some((buf[0], &buf[1..]))
    /// });
    /// let mut after_two = iter.skip_iter(2);
    /// assert_eq!(after_two.next().unwrap(), Some(3));
    /// assert_eq!(after_two.next().unwrap(), Some(4));
    /// ```
    pub fn skip_iter(self, n: usize) -> BoundedIter<'a, T, F>
    where
        F: Clone,
    {
        let mut iter = self;
        let _ = iter.skip(n);
        iter
    }

    /// Peek at the next item without consuming it.
    ///
    /// Returns `Ok(Some(item))` if there is a next item, `Ok(None)` if exhausted,
    /// or `Err` if the parser fails.
    ///
    /// Note: This calls the parser but does not consume input. The parser should
    /// be a pure function for this to be meaningful.
    pub fn peek(&mut self) -> Result<Option<T>> {
        if self.is_exhausted() {
            return Ok(None);
        }
        let remaining = &self.buf[self.consumed..];
        let result: Option<(T, &[u8])> = (self.parser)(remaining);
        Ok(result.map(|(item, _)| item))
    }

    /// Attempts to reverse the iterator.
    ///
    /// Currently not supported for general parsers without collecting all items first.
    /// For fixed-size parsers, use `collect_all` (requires `alloc`) then `into_iter().rev()`.
    pub fn rev(self) -> Result<()>
    where
        F: Fn(&'a [u8]) -> Option<(T, &'a [u8])>,
    {
        Err(Error::InvalidFormat)
    }

    /// Reverse the iterator for fixed-size parsers.
    ///
    /// Returns a `Rev` adapter that iterates from the end to the beginning.
    /// Only works with fixed-size parsers (where element size is known at compile time).
    /// The parser must be the one returned by `fixed_size_parser`.
    ///
    /// # Example
    /// ```rust
    /// use vahi_buf::{BoundedIter, fixed_size_parser};
    ///
    /// let data = [1u8, 2, 3, 4, 5];
    /// let iter = BoundedIter::new(&data, 10, fixed_size_parser::<u8>(1));
    /// let rev_iter = iter.rev_fixed_size::<1>().unwrap();
    /// let items: Vec<_> = rev_iter.map(|r| r.unwrap().unwrap()).collect::<Vec<_>>();
    /// assert_eq!(items, [5, 4, 3, 2, 1]);
    /// ```
    pub fn rev_fixed_size<const SIZE: usize>(self) -> Result<Rev<'a, T, F>>
    where
        T: Copy,
        F: Fn(&'a [u8]) -> Option<(T, &'a [u8])>,
    {
        if self.yielded > 0 || self.consumed > 0 {
            return Err(Error::InvalidFormat); // Can only reverse fresh iterators
        }
        let item_count = self.buf.len() / SIZE;
        let max_items = item_count.min(self.max_items);
        Ok(Rev {
            iter: self,
            index: max_items,
            size: SIZE,
        })
    }

    /// Take at most `n` items, returning a new bounded iterator.
    #[inline]
    pub fn take(self, n: usize) -> BoundedIterTake<'a, T, F> {
        let limit = n.min(self.remaining_items());
        BoundedIterTake {
            iter: self,
            limit,
            taken: 0,
        }
    }

    /// Split the iterator at `mid` items, returning two iterators.
    ///
    /// The first iterator yields up to `mid` items. The second yields the
    /// remainder. Both share the original `max_items` bound (first gets `mid`,
    /// second gets `max_items - mid`). Requires `F: Clone` for the second iterator.
    ///
    /// This consumes the iterator to find the exact byte offset of the split point,
    /// so it takes O(mid) time.
    ///
    /// # Example
    /// ```rust
    /// use vahi_buf::BoundedIter;
    ///
    /// let data = [1u8, 2, 3, 4, 5];
    /// let iter = BoundedIter::new(&data, 10, |buf| {
    ///     if buf.is_empty() { return None; }
    ///     Some((buf[0], &buf[1..]))
    /// });
    /// let (mut first, mut second) = iter.split_at(2);
    /// let mut first_items = [0u8; 2];
    /// let mut second_items = [0u8; 3];
    /// let mut i = 0;
    /// while let Some(v) = first.next().unwrap() {
    ///     first_items[i] = v;
    ///     i += 1;
    /// }
    /// i = 0;
    /// while let Some(v) = second.next().unwrap() {
    ///     second_items[i] = v;
    ///     i += 1;
    /// }
    /// assert_eq!(first_items, [1, 2]);
    /// assert_eq!(second_items, [3, 4, 5]);
    /// ```
    pub fn split_at(self, mid: usize) -> (BoundedIter<'a, T, F>, BoundedIter<'a, T, F>)
    where
        F: Clone,
    {
        let first_limit = mid.min(self.remaining_items());
        let mut split_consumed = self.consumed;
        let mut split_yielded = 0;

        // Consume `first_limit` items to find the exact byte offset
        for _ in 0..first_limit {
            if let Some((_item, new_remaining)) = (self.parser)(&self.buf[split_consumed..]) {
                split_consumed = self.buf.len() - new_remaining.len();
                split_yielded += 1;
            } else {
                break;
            }
        }

        let second_limit = self.max_items.saturating_sub(split_yielded);

        let first = BoundedIter {
            buf: self.buf,
            max_items: split_yielded,
            yielded: 0,
            consumed: self.consumed,
            parser: self.parser.clone(),
            _marker: PhantomData,
        };
        let second = BoundedIter {
            buf: self.buf,
            max_items: second_limit,
            yielded: 0,
            consumed: split_consumed,
            parser: self.parser,
            _marker: PhantomData,
        };
        (first, second)
    }

    /// Map each item to a new type, returning a new bounded iterator.
    #[inline]
    pub fn map<U, G>(self, f: G) -> BoundedIterMap<'a, T, F, G, U>
    where
        G: Fn(T) -> U,
    {
        BoundedIterMap {
            iter: self,
            f,
            _marker: PhantomData,
        }
    }

    /// Filter and map each item, returning a new bounded iterator.
    #[inline]
    pub fn filter_map<U, G>(self, f: G) -> BoundedIterFilterMap<'a, T, F, G, U>
    where
        G: Fn(T) -> Option<U>,
    {
        BoundedIterFilterMap {
            iter: self,
            f,
            _marker: PhantomData,
        }
    }

    /// Enumerate items, returning a new bounded iterator yielding `(index, item)`.
    #[inline]
    pub fn enumerate(self) -> BoundedIterEnumerate<'a, T, F> {
        BoundedIterEnumerate {
            iter: self,
            index: 0,
        }
    }
}

/// Adapter for `take(n)` on a bounded iterator.
pub struct BoundedIterTake<'a, T, F> {
    iter: BoundedIter<'a, T, F>,
    limit: usize,
    taken: usize,
}

impl<'a, T, F> BoundedIterTake<'a, T, F>
where
    F: Fn(&'a [u8]) -> Option<(T, &'a [u8])>,
{
    #[inline]
    pub fn next(&mut self) -> Result<Option<T>> {
        if self.taken >= self.limit {
            return Ok(None);
        }
        let result = self.iter.next()?;
        if result.is_some() {
            self.taken += 1;
        }
        Ok(result)
    }
}

/// Reverse adapter for fixed-size bounded iterators.
pub struct Rev<'a, T, F> {
    iter: BoundedIter<'a, T, F>,
    index: usize,
    size: usize,
}

impl<'a, T, F> Rev<'a, T, F>
where
    F: Fn(&'a [u8]) -> Option<(T, &'a [u8])>,
    T: Copy,
{
    #[inline]
    pub fn next(&mut self) -> Result<Option<T>> {
        if self.index == 0 {
            return Ok(None);
        }
        self.index -= 1;
        let offset = self.index * self.size;
        // SAFETY: We're reading exactly SIZE bytes from a valid offset
        // The original iterator was created with a valid parser and bounds
        if offset + self.size > self.iter.buf.len() {
            return Ok(None);
        }
        let ptr = unsafe { self.iter.buf.as_ptr().add(offset) };
        let item = unsafe { core::ptr::read_unaligned(ptr as *const T) };
        Ok(Some(item))
    }
}

impl<'a, T, F> Iterator for Rev<'a, T, F>
where
    F: Fn(&'a [u8]) -> Option<(T, &'a [u8])>,
    T: Copy,
{
    type Item = Result<Option<T>>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.index == 0 {
            return None;
        }
        self.index -= 1;
        let offset = self.index * self.size;
        if offset + self.size > self.iter.buf.len() {
            return Some(Ok(None));
        }
        let ptr = unsafe { self.iter.buf.as_ptr().add(offset) };
        let item = unsafe { core::ptr::read_unaligned(ptr as *const T) };
        Some(Ok(Some(item)))
    }
}

/// Adapter for `map(f)` on a bounded iterator.
pub struct BoundedIterMap<'a, T, F, G, U> {
    iter: BoundedIter<'a, T, F>,
    f: G,
    _marker: PhantomData<U>,
}

impl<'a, T, F, G, U> BoundedIterMap<'a, T, F, G, U>
where
    F: Fn(&'a [u8]) -> Option<(T, &'a [u8])>,
    G: Fn(T) -> U,
{
    #[inline]
    pub fn next(&mut self) -> Result<Option<U>> {
        self.iter.next().map(|opt| opt.map(&self.f))
    }
}

/// Adapter for `filter_map(f)` on a bounded iterator.
pub struct BoundedIterFilterMap<'a, T, F, G, U> {
    iter: BoundedIter<'a, T, F>,
    f: G,
    _marker: PhantomData<U>,
}

impl<'a, T, F, G, U> BoundedIterFilterMap<'a, T, F, G, U>
where
    F: Fn(&'a [u8]) -> Option<(T, &'a [u8])>,
    G: Fn(T) -> Option<U>,
{
    #[inline]
    pub fn next(&mut self) -> Result<Option<U>> {
        while let Some(item) = self.iter.next()? {
            if let Some(mapped) = (self.f)(item) {
                return Ok(Some(mapped));
            }
        }
        Ok(None)
    }
}

/// Adapter for `enumerate()` on a bounded iterator.
pub struct BoundedIterEnumerate<'a, T, F> {
    iter: BoundedIter<'a, T, F>,
    index: usize,
}

impl<'a, T, F> BoundedIterEnumerate<'a, T, F>
where
    F: Fn(&'a [u8]) -> Option<(T, &'a [u8])>,
{
    #[inline]
    pub fn next(&mut self) -> Result<Option<(usize, T)>> {
        self.iter.next().map(|opt| {
            opt.map(|item| {
                let idx = self.index;
                self.index += 1;
                (idx, item)
            })
        })
    }
}

/// Extension trait for creating bounded iterators from slices.
pub trait BoundedIterExt<'a, T> {
    /// Create a bounded iterator over this slice.
    fn bounded_iter<F>(self, max_items: usize, parser: F) -> BoundedIter<'a, T, F>
    where
        F: Fn(&'a [u8]) -> Option<(T, &'a [u8])>;
}

impl<'a, T> BoundedIterExt<'a, T> for &'a [u8] {
    fn bounded_iter<F>(self, max_items: usize, parser: F) -> BoundedIter<'a, T, F>
    where
        F: Fn(&'a [u8]) -> Option<(T, &'a [u8])>,
    {
        BoundedIter::new(self, max_items, parser)
    }
}

/// Marker trait for types that can be safely read from arbitrary bytes via `read_unaligned`.
///
/// # Safety
///
/// Implementors must guarantee that:
/// - `T: Copy` (no ownership semantics)
/// - `T` has no invalid bit patterns (all bit patterns are valid values)
/// - `T` has no padding that could contain uninitialized data
/// - `T`'s layout is `#[repr(C)]` or `#[repr(transparent)]` compatible
///
/// Types like `u8`, `u16`, `u32`, `u64`, `i32`, `f32`, `#[repr(C)]` structs of such types
/// are safe to implement this for. Types with niches (e.g., `Option<&T>`, `NonNull`),
/// references, or non-`repr(C)` structs are NOT safe.
pub unsafe trait FixedSizeParseable: Copy {}

unsafe impl FixedSizeParseable for u8 {}
unsafe impl FixedSizeParseable for u16 {}
unsafe impl FixedSizeParseable for u32 {}
unsafe impl FixedSizeParseable for u64 {}
unsafe impl FixedSizeParseable for u128 {}
unsafe impl FixedSizeParseable for i8 {}
unsafe impl FixedSizeParseable for i16 {}
unsafe impl FixedSizeParseable for i32 {}
unsafe impl FixedSizeParseable for i64 {}
unsafe impl FixedSizeParseable for i128 {}
unsafe impl FixedSizeParseable for f32 {}
unsafe impl FixedSizeParseable for f64 {}
unsafe impl FixedSizeParseable for usize {}
unsafe impl FixedSizeParseable for isize {}

/// Parser for fixed-size structures.
///
/// Given a size, returns a parser that extracts fixed-size chunks.
/// The type `T` must implement `FixedSizeParseable` (which requires `#[repr(C)]`
/// or equivalent layout and no invalid bit patterns).
/// The `size` parameter must equal `core::mem::size_of::<T>()`.
#[inline]
pub fn fixed_size_parser<T: FixedSizeParseable>(size: usize) -> impl Fn(&[u8]) -> Option<(T, &[u8])> {
    // Runtime check that the provided size matches T's actual size.
    // This catches mismatches where caller passes wrong size.
    assert_eq!(size, core::mem::size_of::<T>(), "fixed_size_parser size must equal size_of::<T>()");

    move |buf| {
        if buf.len() < size {
            return None;
        }
        // SAFETY: T: FixedSizeParseable guarantees all bit patterns are valid.
        // We checked `buf.len() >= size == size_of::<T>()`.
        let item = unsafe { core::ptr::read_unaligned(buf.as_ptr() as *const T) };
        Some((item, &buf[size..]))
    }
}

/// Parser for length-prefixed structures (u32 LE length + data).
pub fn len_prefixed_parser<T, F>(
    max_len: usize,
    parse_payload: F,
) -> impl Fn(&[u8]) -> Option<(T, &[u8])>
where
    F: Fn(&[u8]) -> Option<T> + Copy,
{
    move |buf| {
        if buf.len() < 4 {
            return None;
        }
        let len = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
        if len > max_len || len > buf.len() - 4 {
            return None;
        }
        let payload = &buf[4..4 + len];
        let item = parse_payload(payload)?;
        Some((item, &buf[4 + len..]))
    }
}

/// Parser combinators for building complex parsers from simple ones.
///
/// These combinators work with the `Fn(&[u8]) -> Option<(T, &[u8])>` signature
/// and can be composed to build recursive-descent parsers with bounded iteration.
pub mod combinator {
    use super::*;
    #[cfg(feature = "alloc")]
    use crate::BoundedVecDyn;
    use crate::BoundedVec;

    /// Parse an exact number of bytes.
    pub fn take(n: usize) -> impl Fn(&[u8]) -> Option<(&[u8], &[u8])> {
        move |buf| {
            if buf.len() < n {
                return None;
            }
            Some((&buf[..n], &buf[n..]))
        }
    }

    /// Parse a single byte matching a predicate.
    pub fn byte(pred: impl Fn(u8) -> bool + Copy) -> impl Fn(&[u8]) -> Option<(u8, &[u8])> {
        move |buf| {
            let b = buf.first().copied()?;
            if pred(b) {
                Some((b, &buf[1..]))
            } else {
                None
            }
        }
    }

    /// Parse a specific byte.
    pub fn tag_byte(b: u8) -> impl Fn(&[u8]) -> Option<(u8, &[u8])> {
        move |buf| {
            if buf.first().copied() == Some(b) {
                Some((b, &buf[1..]))
            } else {
                None
            }
        }
    }

    /// Parse a specific byte sequence.
    pub fn tag(bytes: &'static [u8]) -> impl Fn(&[u8]) -> Option<(&[u8], &[u8])> {
        let len = bytes.len();
        move |buf| {
            if buf.len() < len {
                return None;
            }
            if &buf[..len] == bytes {
                Some((&buf[..len], &buf[len..]))
            } else {
                None
            }
        }
    }

    /// Parse a u8 (little-endian).
    pub fn le_u8() -> impl Fn(&[u8]) -> Option<(u8, &[u8])> {
        |buf| {
            if buf.is_empty() { return None; }
            Some((buf[0], &buf[1..]))
        }
    }

    /// Parse a u16 (little-endian).
    pub fn le_u16() -> impl Fn(&[u8]) -> Option<(u16, &[u8])> {
        |buf| {
            if buf.len() < 2 { return None; }
            let val = u16::from_le_bytes([buf[0], buf[1]]);
            Some((val, &buf[2..]))
        }
    }

    /// Parse a u32 (little-endian).
    pub fn le_u32() -> impl Fn(&[u8]) -> Option<(u32, &[u8])> {
        |buf| {
            if buf.len() < 4 { return None; }
            let val = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
            Some((val, &buf[4..]))
        }
    }

    /// Parse a u64 (little-endian).
    pub fn le_u64() -> impl Fn(&[u8]) -> Option<(u64, &[u8])> {
        |buf| {
            if buf.len() < 8 { return None; }
            let val = u64::from_le_bytes([buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7]]);
            Some((val, &buf[8..]))
        }
    }

    /// Parse a u16 (big-endian).
    pub fn be_u16() -> impl Fn(&[u8]) -> Option<(u16, &[u8])> {
        |buf| {
            if buf.len() < 2 { return None; }
            let val = u16::from_be_bytes([buf[0], buf[1]]);
            Some((val, &buf[2..]))
        }
    }

    /// Parse a u32 (big-endian).
    pub fn be_u32() -> impl Fn(&[u8]) -> Option<(u32, &[u8])> {
        |buf| {
            if buf.len() < 4 { return None; }
            let val = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]);
            Some((val, &buf[4..]))
        }
    }

    /// Parse a u64 (big-endian).
    pub fn be_u64() -> impl Fn(&[u8]) -> Option<(u64, &[u8])> {
        |buf| {
            if buf.len() < 8 { return None; }
            let val = u64::from_be_bytes([buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7]]);
            Some((val, &buf[8..]))
        }
    }

    /// Parse a LEB128-encoded unsigned integer.
    pub fn leb128_u64() -> impl Fn(&[u8]) -> Option<(u64, &[u8])> {
        |buf| {
            let mut result = 0u64;
            let mut shift = 0;
            for (i, &byte) in buf.iter().enumerate() {
                result |= ((byte & 0x7F) as u64) << shift;
                if byte & 0x80 == 0 {
                    return Some((result, &buf[i + 1..]));
                }
                shift += 7;
                if shift >= 64 { return None; }
            }
            None
        }
    }

    /// Map the output of a parser.
    pub fn map<P, T, U>(parser: P, f: impl Fn(T) -> U + Copy) -> impl Fn(&[u8]) -> Option<(U, &[u8])>
    where
        P: Fn(&[u8]) -> Option<(T, &[u8])> + Copy,
    {
        move |buf| parser(buf).map(|(t, rest)| (f(t), rest))
    }

    /// Apply a parser, then apply another parser to the result.
    pub fn and_then<P, Q, T, U>(parser: P, next: impl Fn(T) -> Q + Copy) -> impl Fn(&[u8]) -> Option<(U, &[u8])>
    where
        P: Fn(&[u8]) -> Option<(T, &[u8])> + Copy,
        Q: Fn(&[u8]) -> Option<(U, &[u8])> + Copy,
    {
        move |buf| {
            let (t, rest) = parser(buf)?;
            next(t)(rest)
        }
    }

    /// Parse with a fallback parser if the first fails.
    pub fn or<P, Q, T>(first: P, second: Q) -> impl Fn(&[u8]) -> Option<(T, &[u8])>
    where
        P: Fn(&[u8]) -> Option<(T, &[u8])> + Copy,
        Q: Fn(&[u8]) -> Option<(T, &[u8])> + Copy,
    {
        move |buf| first(buf).or_else(|| second(buf))
    }

    /// Parse zero or more repetitions, collecting into a `BoundedVec` (requires alloc).
    #[cfg(feature = "alloc")]
    pub fn many<P, T>(parser: P, max: usize) -> impl Fn(&[u8]) -> Option<(BoundedVecDyn<T>, &[u8])>
    where
        P: Fn(&[u8]) -> Option<(T, &[u8])> + Copy,
        T: Clone,
    {
        use alloc::vec::Vec;
        move |mut buf| {
            let mut vec = BoundedVecDyn::new(max);
            while let Some((item, rest)) = parser(buf) {
                vec.try_push(item).ok()?;
                buf = rest;
            }
            Some((vec, buf))
        }
    }

    /// Parse zero or more repetitions with a fixed-size output array.
    pub fn many_array<P, T, const N: usize>(parser: P) -> impl Fn(&[u8]) -> Option<(BoundedVec<T, N>, &[u8])>
    where
        P: Fn(&[u8]) -> Option<(T, &[u8])> + Copy,
    {
        move |mut buf| {
            let mut vec = BoundedVec::<T, N>::new();
            while let Some((item, rest)) = parser(buf) {
                vec.try_push(item).ok()?;
                buf = rest;
            }
            Some((vec, buf))
        }
    }

    /// Parse a length-prefixed sequence of items into a `BoundedVecDyn` (requires `alloc` feature).
    #[cfg(feature = "alloc")]
    pub fn length_prefixed<P, T>(max_len: usize, item_parser: P) -> impl Fn(&[u8]) -> Option<(BoundedVecDyn<T>, &[u8])>
    where
        P: Fn(&[u8]) -> Option<(T, &[u8])> + Copy,
        T: Clone,
    {
        move |buf| {
            if buf.len() < 4 { return None; }
            let len = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
            if len > max_len || len > buf.len() - 4 { return None; }
            let mut payload = &buf[4..4 + len];
            let mut vec = BoundedVecDyn::new(len);
            while !payload.is_empty() {
                let (item, rest) = item_parser(payload)?;
                vec.try_push(item).ok()?;
                payload = rest;
            }
            Some((vec, &buf[4 + len..]))
        }
    }

    /// Parse a length-prefixed sequence into a fixed-capacity array.
    pub fn length_prefixed_array<P, T, const N: usize>(max_len: usize, item_parser: P) -> impl Fn(&[u8]) -> Option<(BoundedVec<T, N>, &[u8])>
    where
        P: Fn(&[u8]) -> Option<(T, &[u8])> + Copy,
    {
        move |buf| {
            if buf.len() < 4 { return None; }
            let len = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
            if len > max_len || len > buf.len() - 4 { return None; }
            let mut payload = &buf[4..4 + len];
            let mut vec = BoundedVec::<T, N>::new();
            while !payload.is_empty() {
                let (item, rest) = item_parser(payload)?;
                vec.try_push(item).ok()?;
                payload = rest;
            }
            Some((vec, &buf[4 + len..]))
        }
    }

    /// Peek at the next item without consuming.
    pub fn peek<P, T>(parser: P) -> impl Fn(&[u8]) -> Option<(T, &[u8])>
    where
        P: Fn(&[u8]) -> Option<(T, &[u8])> + Copy,
    {
        move |buf| parser(buf).map(|(t, _)| (t, buf))
    }

    /// Try a parser, returning the original buffer on failure.
    ///
    /// On failure, returns `T::default()` with the original buffer.
    /// Requires `T: Default` to avoid uninitialized memory.
    pub fn try_<P, T>(parser: P) -> impl Fn(&[u8]) -> Option<(T, &[u8])>
    where
        P: Fn(&[u8]) -> Option<(T, &[u8])> + Copy,
        T: Default,
    {
        move |buf| parser(buf).or(Some((T::default(), buf)))
    }
}

#[cfg(test)]
#[cfg(feature = "alloc")]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn basic_iteration() {
        let data = [1u8, 2, 3, 4, 5];
        let mut iter = BoundedIter::new(&data, 10, |buf| {
            if buf.is_empty() {
                return None;
            }
            Some((buf[0], &buf[1..]))
        });
        let mut v = Vec::new();
        while let Some(x) = iter.next().unwrap() {
            v.push(x);
        }
        assert_eq!(v, [1, 2, 3, 4, 5]);
    }

    #[test]
    fn respects_max_items() {
        let data = [0u8; 100];
        let mut iter = BoundedIter::new(&data, 3, |buf| Some((buf[0], &buf[1..])));
        assert!(iter.next().unwrap().is_some());
        assert!(iter.next().unwrap().is_some());
        assert!(iter.next().unwrap().is_some());
        assert!(iter.next().unwrap().is_none());
    }

    #[test]
    fn respects_input_end() {
        let data = [1, 2];
        let mut iter = BoundedIter::new(&data, 10, |buf| Some((buf[0], &buf[1..])));
        assert_eq!(iter.next().unwrap(), Some(1));
        assert_eq!(iter.next().unwrap(), Some(2));
        assert_eq!(iter.next().unwrap(), None);
    }

    #[test]
    fn state_tracking() {
        let data = [1, 2, 3];
        let mut iter = BoundedIter::new(&data, 10, |buf| Some((buf[0], &buf[1..])));
        assert_eq!(iter.state().yielded, 0);
        iter.next().unwrap();
        assert_eq!(iter.state().yielded, 1);
        assert_eq!(iter.state().consumed, 1);
        iter.next().unwrap();
        assert_eq!(iter.state().yielded, 2);
        assert_eq!(iter.state().consumed, 2);
    }

    #[test]
    fn fixed_size_parser_works() {
        #[derive(Copy, Clone, Debug, PartialEq)]
        #[repr(C)]
        struct Entry {
            id: u32,
            flags: u16,
            _pad: u16, // explicit padding to make size 8
        }
        // SAFETY: Entry is #[repr(C)] with only FixedSizeParseable fields.
        unsafe impl FixedSizeParseable for Entry {}

        // Data with explicit padding (2 bytes after flags)
        let data = [
            1u8, 0, 0, 0, 0xAA, 0xBB, 0, 0,  // id=1, flags=0xBBAA, pad=0
            2u8, 0, 0, 0, 0xCC, 0xDD, 0, 0,  // id=2, flags=0xDDCC, pad=0
        ];
        let parser = fixed_size_parser::<Entry>(core::mem::size_of::<Entry>());
        let mut iter = BoundedIter::new(&data, 10, parser);
        let e1 = iter.next().unwrap().unwrap();
        let e2 = iter.next().unwrap().unwrap();
        assert_eq!(e1.id, 1);
        assert_eq!(e1.flags, 0xBBAA); // little-endian
        assert_eq!(e2.id, 2);
        assert_eq!(e2.flags, 0xDDCC);
    }

    #[test]
    fn test_len_prefixed_parser() {
        // Test the len_prefixed_parser function with owned String output
        let data = [3, 0, 0, 0, b'a', b'b', b'c', 2, 0, 0, 0, b'd', b'e'];
        let parser = super::len_prefixed_parser(10, |p| {
            core::str::from_utf8(p)
                .ok()
                .map(alloc::string::ToString::to_string)
        });
        let mut iter = BoundedIter::new(&data, 10, parser);
        assert_eq!(iter.next().unwrap().unwrap(), "abc");
        assert_eq!(iter.next().unwrap().unwrap(), "de");
        assert_eq!(iter.next().unwrap(), None);
    }

    #[test]
    fn test_len_prefixed_rejects_oversized() {
        // len=100 but only 10 bytes available
        let data = [100, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let parser = super::len_prefixed_parser(10, |p| Some(p.len()));
        let mut iter = BoundedIter::new(&data, 10, parser);
        assert_eq!(iter.next().unwrap(), None); // Rejected
    }

    #[test]
    fn skip_items() {
        let data = [1, 2, 3, 4, 5];
        let mut iter = BoundedIter::new(&data, 10, |buf| Some((buf[0], &buf[1..])));
        assert_eq!(iter.skip(2).unwrap(), 2);
        assert_eq!(iter.next().unwrap(), Some(3));
    }

    #[test]
    fn next_fixed_size_works() {
        #[derive(Copy, Clone, Debug, PartialEq)]
        #[repr(C)]
        struct Entry {
            id: u32,
            flags: u16,
            _pad: u16, // explicit padding to make size 8
        }
        // SAFETY: Entry is #[repr(C)] with only FixedSizeParseable fields.
        unsafe impl FixedSizeParseable for Entry {}

        // Data with explicit padding (2 bytes after flags)
        let data = [
            1u8, 0, 0, 0, 0xAA, 0xBB, 0, 0,  // id=1, flags=0xBBAA, pad=0
            2u8, 0, 0, 0, 0xCC, 0xDD, 0, 0,  // id=2, flags=0xDDCC, pad=0
        ];
        let size = core::mem::size_of::<Entry>();
        let parser = fixed_size_parser::<Entry>(size);
        let mut iter = BoundedIter::new(&data, 10, parser);
        let e1 = iter.next_fixed_size::<8>().unwrap().unwrap();
        let e2 = iter.next_fixed_size::<8>().unwrap().unwrap();
        assert_eq!(e1.id, 1);
        assert_eq!(e1.flags, 0xBBAA);
        assert_eq!(e2.id, 2);
        assert_eq!(e2.flags, 0xDDCC);
        assert!(iter.next_fixed_size::<8>().unwrap().is_none());
    }

    #[test]
    fn next_fixed_size_respects_bounds() {
        let data = [0u8; 100];
        let parser = fixed_size_parser::<u32>(4);
        let mut iter = BoundedIter::new(&data, 3, parser);
        assert!(iter.next_fixed_size::<4>().unwrap().is_some());
        assert!(iter.next_fixed_size::<4>().unwrap().is_some());
        assert!(iter.next_fixed_size::<4>().unwrap().is_some());
        assert!(iter.next_fixed_size::<4>().unwrap().is_none()); // max_items exhausted
    }

    #[test]
    fn next_fixed_size_respects_input_end() {
        let data = [1, 2, 3, 4, 5, 6];
        let parser = fixed_size_parser::<u32>(4);
        let mut iter = BoundedIter::new(&data, 10, parser);
        assert!(iter.next_fixed_size::<4>().unwrap().is_some()); // reads 4 bytes
        assert!(iter.next_fixed_size::<4>().unwrap().is_none()); // only 2 bytes left
    }
}
