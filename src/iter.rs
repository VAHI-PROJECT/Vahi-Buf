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
    use crate::{BoundedStringDyn, BoundedVecDyn};
    use crate::{BoundedString, BoundedVec};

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

    /// Parse an escaped string (JSON/TOML/YAML style).
    ///
    /// Handles common escape sequences: `\"`, `\\`, `\/`, `\b`, `\f`, `\n`, `\r`, `\t`,
    /// Unicode escapes `\uXXXX` (4 hex digits), and TOML-style `\u{XXXXXX}` (1-6 hex digits).
    ///
    /// Returns the unescaped string as a `BoundedString` (requires knowing max output length
    /// at compile time) or as a heap-allocated string when using `alloc` feature.
    ///
    /// # Arguments
    /// - `quote`: The quote character that delimits the string (e.g., `b'"'` or `b'\''`)
    /// - `max_len`: Maximum output length (after unescaping)
    ///
    /// # Example
    /// ```
    /// use vahi_buf::combinator::escaped_string;
    /// use vahi_buf::BoundedString;
    ///
    /// let parser = escaped_string::<64>(b'"');
    /// let input = br#""hello\nworld""#;
    /// let result = parser(input);
    /// assert!(result.is_some());
    /// let (s, rest) = result.unwrap();
    /// assert_eq!(s.as_str(), "hello\nworld");
    /// assert_eq!(rest, b"");
    /// ```
    pub fn escaped_string<const N: usize>(quote: u8) -> impl Fn(&[u8]) -> Option<(BoundedString<N>, &[u8])> {
        move |buf| {
            if buf.is_empty() || buf[0] != quote {
                return None;
            }
            let mut buf = &buf[1..]; // skip opening quote
            let mut out = BoundedString::<N>::new();

            while let Some(&b) = buf.first() {
                if b == quote {
                    // Closing quote found
                    buf = &buf[1..];
                    return Some((out, buf));
                }
                if b == b'\\' {
                    // Escape sequence
                    buf = &buf[1..];
                    let esc = buf.first().copied()?;
                    buf = &buf[1..];
                    let ch = match esc {
                        b'"' => b'"',
                        b'\\' => b'\\',
                        b'/' => b'/',
                        b'b' => b'\x08',
                        b'f' => b'\x0C',
                        b'n' => b'\n',
                        b'r' => b'\r',
                        b't' => b'\t',
                        b'u' => {
                            // \uXXXX - 4 hex digits
                            if buf.len() < 4 { return None; }
                            let hex = core::str::from_utf8(&buf[..4]).ok()?;
                            let code = u32::from_str_radix(hex, 16).ok()?;
                            buf = &buf[4..];
                            let ch = core::char::from_u32(code)?;
                            // Encode as UTF-8
                            let mut utf8 = [0u8; 4];
                            let encoded = ch.encode_utf8(&mut utf8);
                            out.try_push_str(encoded).ok()?;
                            continue;
                        }
                        b'U' => {
                            // TOML \u{XXXXXX} - 1-6 hex digits
                            if buf.is_empty() || buf[0] != b'{' { return None; }
                            buf = &buf[1..];
                            let end = buf.iter().position(|&b| b == b'}')?;
                            let hex = core::str::from_utf8(&buf[..end]).ok()?;
                            if hex.len() > 6 { return None; }
                            let code = u32::from_str_radix(hex, 16).ok()?;
                            buf = &buf[end + 1..];
                            let ch = core::char::from_u32(code)?;
                            let mut utf8 = [0u8; 4];
                            let encoded = ch.encode_utf8(&mut utf8);
                            out.try_push_str(encoded).ok()?;
                            continue;
                        }
                        _ => return None, // Invalid escape
                    };
                    out.try_push_char(ch as char).ok()?;
                } else {
                    // Regular character
                    out.try_push_char(b as char).ok()?;
                    buf = &buf[1..];
                }
            }
            None // No closing quote found
        }
    }

    /// Parse an escaped string with dynamic capacity (requires `alloc` feature).
    #[cfg(feature = "alloc")]
    pub fn escaped_string_dyn(quote: u8, max_len: usize) -> impl Fn(&[u8]) -> Option<(BoundedStringDyn, &[u8])> {
        move |buf| {
            if buf.is_empty() || buf[0] != quote {
                return None;
            }
            let mut buf = &buf[1..];
            let mut out = BoundedStringDyn::new(max_len);

            while let Some(&b) = buf.first() {
                if b == quote {
                    buf = &buf[1..];
                    return Some((out, buf));
                }
                if b == b'\\' {
                    buf = &buf[1..];
                    let esc = buf.first().copied()?;
                    buf = &buf[1..];
                    let ch = match esc {
                        b'"' => b'"',
                        b'\\' => b'\\',
                        b'/' => b'/',
                        b'b' => b'\x08',
                        b'f' => b'\x0C',
                        b'n' => b'\n',
                        b'r' => b'\r',
                        b't' => b'\t',
                        b'u' => {
                            if buf.len() < 4 { return None; }
                            let hex = core::str::from_utf8(&buf[..4]).ok()?;
                            let code = u32::from_str_radix(hex, 16).ok()?;
                            buf = &buf[4..];
                            let ch = core::char::from_u32(code)?;
                            let mut utf8 = [0u8; 4];
                            let encoded = ch.encode_utf8(&mut utf8);
                            out.try_push_str(encoded).ok()?;
                            continue;
                        }
                        b'U' => {
                            if buf.is_empty() || buf[0] != b'{' { return None; }
                            buf = &buf[1..];
                            let end = buf.iter().position(|&b| b == b'}')?;
                            let hex = core::str::from_utf8(&buf[..end]).ok()?;
                            if hex.len() > 6 { return None; }
                            let code = u32::from_str_radix(hex, 16).ok()?;
                            buf = &buf[end + 1..];
                            let ch = core::char::from_u32(code)?;
                            let mut utf8 = [0u8; 4];
                            let encoded = ch.encode_utf8(&mut utf8);
                            out.try_push_str(encoded).ok()?;
                            continue;
                        }
                        _ => return None,
                    };
                    out.try_push_char(ch as char).ok()?;
                } else {
                    out.try_push_char(b as char).ok()?;
                    buf = &buf[1..];
                }
            }
            None
        }
    }

    /// Parse a raw string (no escapes) up to a delimiter.
    /// Useful for YAML literal/folded scalars or TOML multi-line basic strings.
    pub fn raw_string<const N: usize>(delimiter: &'static [u8]) -> impl Fn(&[u8]) -> Option<(BoundedString<N>, &[u8])> {
        let delim_len = delimiter.len();
        move |buf| {
            let mut out = BoundedString::<N>::new();
            let mut pos = 0;
            while pos + delim_len <= buf.len() {
                if &buf[pos..pos + delim_len] == delimiter {
                    let content = &buf[..pos];
                    out.try_push_str(core::str::from_utf8(content).ok()?).ok()?;
                    return Some((out, &buf[pos + delim_len..]));
                }
                pos += 1;
            }
            None
        }
    }

    /// Skip whitespace (space, tab, newline, carriage return).
    pub fn skip_ws() -> impl Fn(&[u8]) -> Option<((), &[u8])> {
        |mut buf| {
            while let Some(&b) = buf.first() {
                if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                    buf = &buf[1..];
                } else {
                    break;
                }
            }
            Some(((), buf))
        }
    }

    /// Skip whitespace and/or line comments (starting with `#` or `//`).
    pub fn skip_ws_and_comments() -> impl Fn(&[u8]) -> Option<((), &[u8])> {
        |mut buf| {
            loop {
                let mut progressed = false;
                // Skip whitespace
                while let Some(&b) = buf.first() {
                    if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                        buf = &buf[1..];
                        progressed = true;
                    } else {
                        break;
                    }
                }
                // Skip line comments
                if buf.len() >= 2 && buf[0] == b'/' && buf[1] == b'/' {
                    // // comment - skip to end of line
                    buf = &buf[2..];
                    while let Some(&b) = buf.first() {
                        if b == b'\n' { break; }
                        buf = &buf[1..];
                    }
                    progressed = true;
                } else if buf.len() >= 1 && buf[0] == b'#' {
                    // # comment - skip to end of line
                    buf = &buf[1..];
                    while let Some(&b) = buf.first() {
                        if b == b'\n' { break; }
                        buf = &buf[1..];
                    }
                    progressed = true;
                }
                if !progressed { break; }
            }
            Some(((), buf))
        }
    }

    /// Parse an identifier (alphanumeric + underscore, starting with letter or underscore).
    pub fn identifier<const N: usize>() -> impl Fn(&[u8]) -> Option<(BoundedString<N>, &[u8])> {
        |buf| {
            let mut out = BoundedString::<N>::new();
            let mut pos = 0;
            let first = buf.first().copied()?;
            if !first.is_ascii_alphabetic() && first != b'_' {
                return None;
            }
            out.try_push_char(first as char).ok()?;
            pos = 1;
            while pos < buf.len() {
                let b = buf[pos];
                if b.is_ascii_alphanumeric() || b == b'_' {
                    out.try_push_char(b as char).ok()?;
                    pos += 1;
                } else {
                    break;
                }
            }
            Some((out, &buf[pos..]))
        }
    }

    /// Parse a number (integer, float, hex, octal, binary, scientific notation).
    /// Returns the raw number string for the caller to parse further.
    pub fn number_string<const N: usize>() -> impl Fn(&[u8]) -> Option<(BoundedString<N>, &[u8])> {
        |buf| {
            let mut out = BoundedString::<N>::new();
            let mut pos = 0;

            // Optional sign
            if pos < buf.len() && (buf[pos] == b'+' || buf[pos] == b'-') {
                out.try_push_char(buf[pos] as char).ok()?;
                pos += 1;
            }

            // Hex/octal/binary prefix
            if pos + 1 < buf.len() && buf[pos] == b'0' {
                match buf[pos + 1] {
                    b'x' | b'X' => {
                        out.try_push_str("0x").ok()?;
                        pos += 2;
                        while pos < buf.len() && buf[pos].is_ascii_hexdigit() {
                            out.try_push_char(buf[pos] as char).ok()?;
                            pos += 1;
                        }
                        if pos == 2 || (pos == 3 && buf[2] == b'0') { return None; } // Must have at least one hex digit
                        return Some((out, &buf[pos..]));
                    }
                    b'o' | b'O' => {
                        out.try_push_str("0o").ok()?;
                        pos += 2;
                        while pos < buf.len() && matches!(buf[pos], b'0'..=b'7') {
                            out.try_push_char(buf[pos] as char).ok()?;
                            pos += 1;
                        }
                        if pos == 2 { return None; }
                        return Some((out, &buf[pos..]));
                    }
                    b'b' | b'B' => {
                        out.try_push_str("0b").ok()?;
                        pos += 2;
                        while pos < buf.len() && matches!(buf[pos], b'0' | b'1') {
                            out.try_push_char(buf[pos] as char).ok()?;
                            pos += 1;
                        }
                        if pos == 2 { return None; }
                        return Some((out, &buf[pos..]));
                    }
                    _ => {}
                }
            }

            // Decimal digits
            let mut has_digits = false;
            while pos < buf.len() && buf[pos].is_ascii_digit() {
                out.try_push_char(buf[pos] as char).ok()?;
                pos += 1;
                has_digits = true;
            }

            // Fractional part
            if pos < buf.len() && buf[pos] == b'.' {
                out.try_push_char('.').ok()?;
                pos += 1;
                while pos < buf.len() && buf[pos].is_ascii_digit() {
                    out.try_push_char(buf[pos] as char).ok()?;
                    pos += 1;
                    has_digits = true;
                }
            }

            // Exponent
            if pos < buf.len() && (buf[pos] == b'e' || buf[pos] == b'E') {
                out.try_push_char('e').ok()?;
                pos += 1;
                if pos < buf.len() && (buf[pos] == b'+' || buf[pos] == b'-') {
                    out.try_push_char(buf[pos] as char).ok()?;
                    pos += 1;
                }
                let mut exp_digits = false;
                while pos < buf.len() && buf[pos].is_ascii_digit() {
                    out.try_push_char(buf[pos] as char).ok()?;
                    pos += 1;
                    exp_digits = true;
                }
                if !exp_digits { return None; }
            }

            if !has_digits { return None; }
            Some((out, &buf[pos..]))
        }
    }

/// JSON value type using bounded collections.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue<const N: usize, const M: usize> {
    /// JSON null value.
    Null,
    /// JSON boolean value.
    Bool(bool),
    /// JSON number stored as a string (to preserve precision).
    Number(BoundedString<N>),
    /// JSON string value.
    String(BoundedString<N>),
    /// JSON array value.
    Array(BoundedVec<Box<JsonValue<N, M>>, M>),
    /// JSON object value.
    Object(BoundedVec<(BoundedString<N>, Box<JsonValue<N, M>>), M>),
}

impl<const N: usize, const M: usize> Default for JsonValue<N, M> {
    fn default() -> Self {
        JsonValue::Null
    }
}

/// JSON value type with dynamic capacity (requires `alloc`).
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValueDyn {
    /// JSON null value.
    Null,
    /// JSON boolean value.
    Bool(bool),
    /// JSON number stored as a string (to preserve precision).
    Number(BoundedStringDyn),
    /// JSON string value.
    String(BoundedStringDyn),
    /// JSON array value.
    Array(BoundedVecDyn<JsonValueDyn>),
    /// JSON object value.
    Object(BoundedVecDyn<(BoundedStringDyn, JsonValueDyn)>),
}

#[cfg(feature = "alloc")]
impl Default for JsonValueDyn {
    fn default() -> Self {
        JsonValueDyn::Null
    }
}

/// Parse a JSON string (double-quoted with escapes).
pub fn json_string<const N: usize>() -> impl Fn(&[u8]) -> Option<(BoundedString<N>, &[u8])> {
    escaped_string::<N>(b'"')
}

/// Parse a JSON string with dynamic capacity (requires `alloc`).
#[cfg(feature = "alloc")]
pub fn json_string_dyn(max_len: usize) -> impl Fn(&[u8]) -> Option<(BoundedStringDyn, &[u8])> {
    escaped_string_dyn(b'"', max_len)
}

/// Parse a JSON number (delegates to number_string).
pub fn json_number<const N: usize>() -> impl Fn(&[u8]) -> Option<(BoundedString<N>, &[u8])> {
    number_string::<N>()
}


/// Parse JSON `true`, `false`, or `null`.
pub fn json_bool_or_null<const N: usize>() -> impl Fn(&[u8]) -> Option<(JsonValue<N, 0>, &[u8])> {
    |buf| {
        if buf.len() >= 4 && &buf[..4] == b"true" {
            return Some((JsonValue::Bool(true), &buf[4..]));
        }
        if buf.len() >= 5 && &buf[..5] == b"false" {
            return Some((JsonValue::Bool(false), &buf[5..]));
        }
        if buf.len() >= 4 && &buf[..4] == b"null" {
            return Some((JsonValue::Null, &buf[4..]));
        }
        None
    }
}

/// Parse a JSON value (recursive, with depth limit).
///
/// # Arguments
/// - `max_depth`: Maximum nesting depth for arrays/objects
/// - `max_items`: Maximum items in arrays/objects
/// - `max_str_len`: Maximum string length
///
/// Returns a parser that produces `JsonValue<N, M>` where N is max_str_len and M is max_items.
pub fn json_value<const N: usize, const M: usize>(
    max_depth: usize,
) -> impl Fn(&[u8]) -> Option<(JsonValue<N, M>, &[u8])>
{
    // Use a recursive closure via a helper function
    move |buf| {
        fn parse_json_inner<const N: usize, const M: usize>(
            buf: &[u8],
            depth: usize,
            max_depth: usize,
        ) -> Option<(JsonValue<N, M>, &[u8])>
        {
            if depth > max_depth {
                return None;
            }

            // Skip whitespace
            let mut buf = buf;
            while let Some(&b) = buf.first() {
                if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                    buf = &buf[1..];
                } else {
                    break;
                }
            }

            if buf.is_empty() {
                return None;
            }

            match buf[0] {
                b'n' => {
                    // null
                    if buf.len() >= 4 && &buf[..4] == b"null" {
                        Some((JsonValue::Null, &buf[4..]))
                    } else {
                        None
                    }
                }
                b't' => {
                    // true
                    if buf.len() >= 4 && &buf[..4] == b"true" {
                        Some((JsonValue::Bool(true), &buf[4..]))
                    } else {
                        None
                    }
                }
                b'f' => {
                    // false
                    if buf.len() >= 5 && &buf[..5] == b"false" {
                        Some((JsonValue::Bool(false), &buf[5..]))
                    } else {
                        None
                    }
                }
                b'"' => {
                    // String
                    let parser = json_string::<N>();
                    parser(buf).map(|(s, rest)| (JsonValue::String(s), rest))
                }
                b'[' => {
                    // Array
                    json_array_parser::<N, M>(depth + 1, max_depth)(buf)
                }
                b'{' => {
                    // Object
                    json_object_parser::<N, M>(depth + 1, max_depth)(buf)
                }
                b'-' | b'0'..=b'9' => {
                    // Number
                    let parser = json_number::<N>();
                    parser(buf).map(|(n, rest)| (JsonValue::Number(n), rest))
                }
                _ => None,
            }
        }

        parse_json_inner::<N, M>(buf, 0, max_depth)
    }
}

/// JSON array parser (internal, takes current depth).
fn json_array_parser<const N: usize, const M: usize>(
    depth: usize,
    max_depth: usize,
) -> impl Fn(&[u8]) -> Option<(JsonValue<N, M>, &[u8])>
{
    move |buf| {
        if buf.is_empty() || buf[0] != b'[' {
            return None;
        }
        let mut buf = &buf[1..];
        let mut arr = BoundedVec::<Box<JsonValue<N, M>>, M>::new();

        // Skip whitespace
        while let Some(&b) = buf.first() {
            if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                buf = &buf[1..];
            } else {
                break;
            }
        }

        // Empty array
        if buf.first() == Some(&b']') {
            return Some((JsonValue::Array(arr), &buf[1..]));
        }

        // Parse elements
        let value_parser = json_value::<N, M>(max_depth);
        loop {
            let (val, rest) = value_parser(buf)?;
            arr.try_push(Box::new(val)).ok()?;
            buf = rest;

            // Skip whitespace
            while let Some(&b) = buf.first() {
                if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                    buf = &buf[1..];
                } else {
                    break;
                }
            }

            if buf.first() == Some(&b']') {
                return Some((JsonValue::Array(arr), &buf[1..]));
            }
            if buf.first() == Some(&b',') {
                buf = &buf[1..];
                // Skip whitespace after comma
                while let Some(&b) = buf.first() {
                    if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                        buf = &buf[1..];
                    } else {
                        break;
                    }
                }
                continue;
            }
            return None;
        }
    }
}

/// JSON object parser (internal, takes current depth).
fn json_object_parser<const N: usize, const M: usize>(
    depth: usize,
    max_depth: usize,
) -> impl Fn(&[u8]) -> Option<(JsonValue<N, M>, &[u8])>
{
    move |buf| {
        if buf.is_empty() || buf[0] != b'{' {
            return None;
        }
        let mut buf = &buf[1..];
        let mut obj = BoundedVec::<(BoundedString<N>, Box<JsonValue<N, M>>), M>::new();

        // Skip whitespace
        while let Some(&b) = buf.first() {
            if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                buf = &buf[1..];
            } else {
                break;
            }
        }

        // Empty object
        if buf.first() == Some(&b'}') {
            return Some((JsonValue::Object(obj), &buf[1..]));
        }

        // Parse key-value pairs
        let key_parser = json_string::<N>();
        let value_parser = json_value::<N, M>(max_depth);

        loop {
            let (key, rest) = key_parser(buf)?;
            buf = rest;

            // Skip whitespace
            while let Some(&b) = buf.first() {
                if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                    buf = &buf[1..];
                } else {
                    break;
                }
            }

            if buf.first() != Some(&b':') {
                return None;
            }
            buf = &buf[1..];

            // Skip whitespace after colon
            while let Some(&b) = buf.first() {
                if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                    buf = &buf[1..];
                } else {
                    break;
                }
            }

            let (val, rest) = value_parser(buf)?;
            obj.try_push((key, Box::new(val))).ok()?;
            buf = rest;

            // Skip whitespace
            while let Some(&b) = buf.first() {
                if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                    buf = &buf[1..];
                } else {
                    break;
                }
            }

            if buf.first() == Some(&b'}') {
                return Some((JsonValue::Object(obj), &buf[1..]));
            }
            if buf.first() == Some(&b',') {
                buf = &buf[1..];
                // Skip whitespace after comma
                while let Some(&b) = buf.first() {
                    if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                        buf = &buf[1..];
                    } else {
                        break;
                    }
                }
                continue;
            }
            return None;
        }
    }
}

/// Parse a complete JSON document.
pub fn parse_json<const N: usize, const M: usize>(
    buf: &[u8],
    max_depth: usize,
) -> Option<(JsonValue<N, M>, &[u8])> {
    let parser = json_value::<N, M>(max_depth);
    parser(buf)
}

/// Parse a JSON document with dynamic capacity (requires `alloc`).
#[cfg(feature = "alloc")]
pub fn parse_json_dyn(
    buf: &[u8],
    max_depth: usize,
    max_str_len: usize,
    max_items: usize,
) -> Option<(JsonValueDyn, &[u8])> {
    fn parse_json_dyn_inner(
        buf: &[u8],
        depth: usize,
        max_depth: usize,
        max_str_len: usize,
        max_items: usize,
    ) -> Option<(JsonValueDyn, &[u8])> {
        if depth > max_depth {
            return None;
        }

        let mut buf = buf;
        while let Some(&b) = buf.first() {
            if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                buf = &buf[1..];
            } else {
                break;
            }
        }

        if buf.is_empty() {
            return None;
        }

        match buf[0] {
            b'n' => {
                if buf.len() >= 4 && &buf[..4] == b"null" {
                    Some((JsonValueDyn::Null, &buf[4..]))
                } else {
                    None
                }
            }
            b't' => {
                if buf.len() >= 4 && &buf[..4] == b"true" {
                    Some((JsonValueDyn::Bool(true), &buf[4..]))
                } else {
                    None
                }
            }
            b'f' => {
                if buf.len() >= 5 && &buf[..5] == b"false" {
                    Some((JsonValueDyn::Bool(false), &buf[5..]))
                } else {
                    None
                }
            }
            b'"' => {
                let parser = json_string_dyn(max_str_len);
                parser(buf).map(|(s, rest)| (JsonValueDyn::String(s), rest))
            }
            b'[' => {
                // Array
                let mut buf = &buf[1..];
                let mut arr = BoundedVecDyn::new(max_items);

                while let Some(&b) = buf.first() {
                    if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                        buf = &buf[1..];
                    } else {
                        break;
                    }
                }

                if buf.first() == Some(&b']') {
                    return Some((JsonValueDyn::Array(arr), &buf[1..]));
                }

                loop {
                    let (val, rest) = parse_json_dyn_inner(buf, depth + 1, max_depth, max_str_len, max_items)?;
                    arr.try_push(val).ok()?;
                    buf = rest;

                    while let Some(&b) = buf.first() {
                        if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                            buf = &buf[1..];
                        } else {
                            break;
                        }
                    }

                    if buf.first() == Some(&b']') {
                        return Some((JsonValueDyn::Array(arr), &buf[1..]));
                    }
                    if buf.first() == Some(&b',') {
                        buf = &buf[1..];
                        while let Some(&b) = buf.first() {
                            if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                                buf = &buf[1..];
                            } else {
                                break;
                            }
                        }
                        continue;
                    }
                    return None;
                }
            }
            b'{' => {
                // Object
                let mut buf = &buf[1..];
                let mut obj = BoundedVecDyn::new(max_items);

                while let Some(&b) = buf.first() {
                    if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                        buf = &buf[1..];
                    } else {
                        break;
                    }
                }

                if buf.first() == Some(&b'}') {
                    return Some((JsonValueDyn::Object(obj), &buf[1..]));
                }

                let key_parser = json_string_dyn(max_str_len);

                loop {
                    let (key, rest) = key_parser(buf)?;
                    buf = rest;

                    while let Some(&b) = buf.first() {
                        if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                            buf = &buf[1..];
                        } else {
                            break;
                        }
                    }

                    if buf.first() != Some(&b':') {
                        return None;
                    }
                    buf = &buf[1..];

                    while let Some(&b) = buf.first() {
                        if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                            buf = &buf[1..];
                        } else {
                            break;
                        }
                    }

                    let (val, rest) = parse_json_dyn_inner(buf, depth + 1, max_depth, max_str_len, max_items)?;
                    obj.try_push((key, val)).ok()?;
                    buf = rest;

                    while let Some(&b) = buf.first() {
                        if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                            buf = &buf[1..];
                        } else {
                            break;
                        }
                    }

                    if buf.first() == Some(&b'}') {
                        return Some((JsonValueDyn::Object(obj), &buf[1..]));
                    }
                    if buf.first() == Some(&b',') {
                        buf = &buf[1..];
                        while let Some(&b) = buf.first() {
                            if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                                buf = &buf[1..];
                            } else {
                                break;
                            }
                        }
                        continue;
                    }
                    return None;
                }
            }
            b'-' | b'0'..=b'9' => {
                let parser = number_string_dyn(max_str_len);
                parser(buf).map(|(n, rest)| (JsonValueDyn::Number(n), rest))
            }
            _ => None,
        }
    }

    parse_json_dyn_inner(buf, 0, max_depth, max_str_len, max_items)
}

/// Number string parser with dynamic capacity (requires `alloc`).
#[cfg(feature = "alloc")]
fn number_string_dyn(max_len: usize) -> impl Fn(&[u8]) -> Option<(BoundedStringDyn, &[u8])> {
    move |buf| {
        let mut out = BoundedStringDyn::new(max_len);
        let mut pos = 0;

        if pos < buf.len() && (buf[pos] == b'+' || buf[pos] == b'-') {
            out.try_push_char(buf[pos] as char).ok()?;
            pos += 1;
        }

        if pos + 1 < buf.len() && buf[pos] == b'0' {
            match buf[pos + 1] {
                b'x' | b'X' => {
                    out.try_push_str("0x").ok()?;
                    pos += 2;
                    while pos < buf.len() && buf[pos].is_ascii_hexdigit() {
                        out.try_push_char(buf[pos] as char).ok()?;
                        pos += 1;
                    }
                    if pos == 2 || (pos == 3 && buf[2] == b'0') { return None; }
                    return Some((out, &buf[pos..]));
                }
                b'o' | b'O' => {
                    out.try_push_str("0o").ok()?;
                    pos += 2;
                    while pos < buf.len() && matches!(buf[pos], b'0'..=b'7') {
                        out.try_push_char(buf[pos] as char).ok()?;
                        pos += 1;
                    }
                    if pos == 2 { return None; }
                    return Some((out, &buf[pos..]));
                }
                b'b' | b'B' => {
                    out.try_push_str("0b").ok()?;
                    pos += 2;
                    while pos < buf.len() && matches!(buf[pos], b'0' | b'1') {
                        out.try_push_char(buf[pos] as char).ok()?;
                        pos += 1;
                    }
                    if pos == 2 { return None; }
                    return Some((out, &buf[pos..]));
                }
                _ => {}
            }
        }

        let mut has_digits = false;
        while pos < buf.len() && buf[pos].is_ascii_digit() {
            out.try_push_char(buf[pos] as char).ok()?;
            pos += 1;
            has_digits = true;
        }

        if pos < buf.len() && buf[pos] == b'.' {
            out.try_push_char('.').ok()?;
            pos += 1;
            while pos < buf.len() && buf[pos].is_ascii_digit() {
                out.try_push_char(buf[pos] as char).ok()?;
                pos += 1;
                has_digits = true;
            }
        }

        if pos < buf.len() && (buf[pos] == b'e' || buf[pos] == b'E') {
            out.try_push_char('e').ok()?;
            pos += 1;
            if pos < buf.len() && (buf[pos] == b'+' || buf[pos] == b'-') {
                out.try_push_char(buf[pos] as char).ok()?;
                pos += 1;
            }
            let mut exp_digits = false;
            while pos < buf.len() && buf[pos].is_ascii_digit() {
                out.try_push_char(buf[pos] as char).ok()?;
                pos += 1;
                exp_digits = true;
            }
            if !exp_digits { return None; }
        }

        if !has_digits { return None; }
        Some((out, &buf[pos..]))
    }
}

/// HTTP request line parser: METHOD /path HTTP/x.y
pub fn http_request_line<const N: usize, const P: usize>(
) -> impl Fn(&[u8]) -> Option<((BoundedString<N>, BoundedString<P>, u8, u8), &[u8])> {
    |buf| {
        // Parse method
        let mut method = BoundedString::<N>::new();
        let mut pos = 0;
        while pos < buf.len() && buf[pos] != b' ' {
            method.try_push_char(buf[pos] as char).ok()?;
            pos += 1;
        }
        if pos >= buf.len() || buf[pos] != b' ' { return None; }
        pos += 1; // skip space

        // Parse path
        let mut path = BoundedString::<P>::new();
        while pos < buf.len() && buf[pos] != b' ' {
            path.try_push_char(buf[pos] as char).ok()?;
            pos += 1;
        }
        if pos >= buf.len() || buf[pos] != b' ' { return None; }
        pos += 1; // skip space

        // Parse HTTP version
        if pos + 8 > buf.len() { return None; }
        if &buf[pos..pos + 5] != b"HTTP/" { return None; }
        pos += 5;
        let major = buf[pos] as char;
        if !major.is_ascii_digit() { return None; }
        pos += 1;
        if pos >= buf.len() || buf[pos] != b'.' { return None; }
        pos += 1;
        let minor = buf[pos] as char;
        if !minor.is_ascii_digit() { return None; }
        pos += 1;

        // Expect CRLF
        if pos + 1 >= buf.len() { return None; }
        if buf[pos] != b'\r' || buf[pos + 1] != b'\n' { return None; }
        pos += 2;

        Some(((method, path, major as u8 - b'0', minor as u8 - b'0'), &buf[pos..]))
    }
}

/// HTTP status line parser: HTTP/x.y CODE REASON
pub fn http_status_line<const P: usize>(
) -> impl Fn(&[u8]) -> Option<((u8, u8, u16, BoundedString<P>), &[u8])> {
    |buf| {
        // Parse HTTP version
        if buf.len() < 9 || &buf[..5] != b"HTTP/" { return None; }
        let major = buf[5] as char;
        if !major.is_ascii_digit() { return None; }
        if buf[6] != b'.' { return None; }
        let minor = buf[7] as char;
        if !minor.is_ascii_digit() { return None; }
        if buf[8] != b' ' { return None; }
        let mut pos = 9;

        // Parse status code (3 digits)
        if pos + 3 > buf.len() { return None; }
        let code_str = core::str::from_utf8(&buf[pos..pos + 3]).ok()?;
        let code: u16 = code_str.parse().ok()?;
        pos += 3;

        if pos >= buf.len() || buf[pos] != b' ' { return None; }
        pos += 1;

        // Parse reason phrase
        let mut reason = BoundedString::<P>::new();
        while pos + 1 < buf.len() && !(buf[pos] == b'\r' && buf[pos + 1] == b'\n') {
            reason.try_push_char(buf[pos] as char).ok()?;
            pos += 1;
        }
        if pos + 1 >= buf.len() { return None; }
        if buf[pos] != b'\r' || buf[pos + 1] != b'\n' { return None; }
        pos += 2;

        Some(((major as u8 - b'0', minor as u8 - b'0', code, reason), &buf[pos..]))
    }
}

/// HTTP header parser: Name: value (with line folding support)
pub fn http_header<const N: usize, const V: usize>(
) -> impl Fn(&[u8]) -> Option<((BoundedString<N>, BoundedString<V>), &[u8])> {
    |buf| {
        // Parse header name
        let mut name = BoundedString::<N>::new();
        let mut pos = 0;
        while pos < buf.len() && buf[pos] != b':' {
            let c = buf[pos] as char;
            if !c.is_ascii_alphanumeric() && c != '-' && c != '_' { return None; }
            name.try_push_char(c).ok()?;
            pos += 1;
        }
        if pos >= buf.len() || buf[pos] != b':' { return None; }
        pos += 1; // skip colon

        // Skip optional whitespace
        while pos < buf.len() && (buf[pos] == b' ' || buf[pos] == b'\t') {
            pos += 1;
        }

        // Parse header value (with line folding)
        let mut value = BoundedString::<V>::new();
        while pos < buf.len() {
            if pos + 1 < buf.len() && buf[pos] == b'\r' && buf[pos + 1] == b'\n' {
                // Check for line folding (next line starts with space or tab)
                if pos + 3 < buf.len() && (buf[pos + 2] == b' ' || buf[pos + 2] == b'\t') {
                    pos += 3; // skip CRLF + space/tab
                    value.try_push_char(' ').ok()?; // replace with single space
                    continue;
                } else {
                    // End of headers
                    pos += 2;
                    break;
                }
            }
            value.try_push_char(buf[pos] as char).ok()?;
            pos += 1;
        }

        Some(((name, value), &buf[pos..]))
    }
}

/// HTTP headers parser (multiple headers)
pub fn http_headers<const N: usize, const V: usize, const H: usize>(
    max_headers: usize,
) -> impl Fn(&[u8]) -> Option<(BoundedVec<(BoundedString<N>, BoundedString<V>), H>, &[u8])> {
    let header_parser = http_header::<N, V>();
    move |mut buf| {
        let mut headers = BoundedVec::<(BoundedString<N>, BoundedString<V>), H>::new();
        let mut count = 0;
        while count < max_headers {
            if buf.len() >= 2 && buf[0] == b'\r' && buf[1] == b'\n' {
                // End of headers
                buf = &buf[2..];
                break;
            }
            let ((name, value), rest) = header_parser(buf)?;
            headers.try_push((name, value)).ok()?;
            buf = rest;
            count += 1;
        }
        Some((headers, buf))
    }
}

/// HTTP request parser (request line + headers)
pub fn http_request<const MN: usize, const MP: usize, const HN: usize, const HV: usize, const HH: usize>(
    max_headers: usize,
) -> impl Fn(&[u8]) -> Option<((BoundedString<MN>, BoundedString<MP>, u8, u8, BoundedVec<(BoundedString<HN>, BoundedString<HV>), HH>), &[u8])> {
    let request_line_parser = http_request_line::<MN, MP>();
    let headers_parser = http_headers::<HN, HV, HH>(max_headers);
    move |buf| {
        let ((method, path, major, minor), rest) = request_line_parser(buf)?;
        let (headers, rest) = headers_parser(rest)?;
        Some(((method, path, major, minor, headers), rest))
    }
}

/// HTTP response parser (status line + headers)
pub fn http_response<const SP: usize, const HN: usize, const HV: usize, const HH: usize>(
    max_headers: usize,
) -> impl Fn(&[u8]) -> Option<((u8, u8, u16, BoundedString<SP>, BoundedVec<(BoundedString<HN>, BoundedString<HV>), HH>), &[u8])> {
    let status_line_parser = http_status_line::<SP>();
    let headers_parser = http_headers::<HN, HV, HH>(max_headers);
    move |buf| {
        let ((major, minor, code, reason), rest) = status_line_parser(buf)?;
        let (headers, rest) = headers_parser(rest)?;
        Some(((major, minor, code, reason, headers), rest))
    }
}

/// Chunked transfer encoding parser
pub fn http_chunked<const N: usize>(
) -> impl Fn(&[u8]) -> Option<(BoundedVec<BoundedString<N>, N>, &[u8])> {
    |mut buf| {
        let mut chunks = BoundedVec::<BoundedString<N>, N>::new();
        loop {
            // Parse chunk size (hex)
            let mut size_str = BoundedString::<16>::new();
            let mut pos = 0;
            while pos < buf.len() && buf[pos] != b'\r' {
                let c = buf[pos] as char;
                if !c.is_ascii_hexdigit() { return None; }
                size_str.try_push_char(c).ok()?;
                pos += 1;
            }
            if pos + 1 >= buf.len() { return None; }
            if buf[pos] != b'\r' || buf[pos + 1] != b'\n' { return None; }
            pos += 2;

            let size = usize::from_str_radix(size_str.as_str(), 16).ok()?;
            if size == 0 {
                // Last chunk
                // Skip optional trailer headers (simplified - just skip to end)
                while pos + 1 < buf.len() && !(buf[pos] == b'\r' && buf[pos + 1] == b'\n') {
                    pos += 1;
                }
                if pos + 1 < buf.len() && buf[pos] == b'\r' && buf[pos + 1] == b'\n' {
                    pos += 2;
                }
                return Some((chunks, &buf[pos..]));
            }

            if pos + size > buf.len() { return None; }
            let mut chunk_data = BoundedString::<N>::new();
            chunk_data.try_push_str(core::str::from_utf8(&buf[pos..pos + size]).ok()?).ok()?;
            chunks.try_push(chunk_data).ok()?;
            pos += size;

            if pos + 1 >= buf.len() { return None; }
            if buf[pos] != b'\r' || buf[pos + 1] != b'\n' { return None; }
            pos += 2;
            buf = &buf[pos..];
        }
    }
}

/// TOML value type using bounded collections.
#[derive(Debug, Clone, PartialEq)]
pub enum TomlValue<const N: usize, const M: usize> {
    /// TOML string value.
    String(BoundedString<N>),
    /// TOML integer value.
    Integer(i64),
    /// TOML float value.
    Float(f64),
    /// TOML boolean value.
    Bool(bool),
    /// TOML datetime value (stored as string).
    Datetime(BoundedString<N>),
    /// TOML array value.
    Array(BoundedVec<Box<TomlValue<N, M>>, M>),
    /// TOML inline table value.
    InlineTable(BoundedVec<(BoundedString<N>, Box<TomlValue<N, M>>), M>),
}

impl<const N: usize, const M: usize> Default for TomlValue<N, M> {
    fn default() -> Self {
        TomlValue::String(BoundedString::new())
    }
}

/// TOML value type with dynamic capacity (requires `alloc`).
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
pub enum TomlValueDyn {
    /// TOML string value.
    String(BoundedStringDyn),
    /// TOML integer value.
    Integer(i64),
    /// TOML float value.
    Float(f64),
    /// TOML boolean value.
    Bool(bool),
    /// TOML datetime value (stored as string).
    Datetime(BoundedStringDyn),
    /// TOML array value.
    Array(BoundedVecDyn<TomlValueDyn>),
    /// TOML inline table value.
    InlineTable(BoundedVecDyn<(BoundedStringDyn, TomlValueDyn)>),
}

#[cfg(feature = "alloc")]
impl Default for TomlValueDyn {
    fn default() -> Self {
        TomlValueDyn::String(BoundedStringDyn::new(0))
    }
}

/// Parse a TOML bare key (alphanumeric, underscore, hyphen).
pub fn toml_bare_key<const N: usize>() -> impl Fn(&[u8]) -> Option<(BoundedString<N>, &[u8])> {
    |buf| {
        let mut out = BoundedString::<N>::new();
        let mut pos = 0;
        if pos >= buf.len() { return None; }
        let first = buf[pos] as char;
        if !first.is_ascii_alphanumeric() && first != '_' && first != '-' { return None; }
        out.try_push_char(first).ok()?;
        pos += 1;
        while pos < buf.len() {
            let c = buf[pos] as char;
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                out.try_push_char(c).ok()?;
                pos += 1;
            } else {
                break;
            }
        }
        Some((out, &buf[pos..]))
    }
}

/// Parse a TOML dotted key (bare key separated by dots).
pub fn toml_dotted_key<const N: usize>() -> impl Fn(&[u8]) -> Option<(BoundedString<N>, &[u8])> {
    |buf| {
        let mut out = BoundedString::<N>::new();
        let mut pos = 0;
        loop {
            let key_parser = toml_bare_key::<N>();
            let (key, rest) = key_parser(&buf[pos..])?;
            if out.len() > 0 {
                out.try_push_char('.').ok()?;
            }
            out.try_push_str(key.as_str()).ok()?;
            pos = buf.len() - rest.len();
            if rest.is_empty() || rest[0] != b'.' {
                break;
            }
            pos += 1; // skip dot
        }
        Some((out, &buf[pos..]))
    }
}

/// Parse a TOML key (bare or quoted).
pub fn toml_key<const N: usize>() -> impl Fn(&[u8]) -> Option<(BoundedString<N>, &[u8])> {
    |buf| {
        // Try quoted key first (basic string)
        if !buf.is_empty() && buf[0] == b'"' {
            let parser = escaped_string::<N>(b'"');
            parser(buf).map(|(s, rest)| (s, rest))
        } else {
            // Bare key or dotted key
            let parser = toml_dotted_key::<N>();
            parser(buf)
        }
    }
}

/// Parse a TOML value (string, number, boolean, array, inline table, datetime).
pub fn toml_value<const N: usize, const M: usize>(
) -> impl Fn(&[u8]) -> Option<(TomlValue<N, M>, &[u8])>
{
    move |buf| {
        // Skip whitespace
        let mut buf = buf;
        while let Some(&b) = buf.first() {
            if b == b' ' || b == b'\t' { buf = &buf[1..]; } else { break; }
        }

        if buf.is_empty() { return None; }

        match buf[0] {
            b'"' => {
                // Basic string
                let parser = escaped_string::<N>(b'"');
                parser(buf).map(|(s, rest)| (TomlValue::String(s), rest))
            }
            b'\'' => {
                // Literal string (no escapes)
                let mut buf = &buf[1..];
                let mut out = BoundedString::<N>::new();
                let mut pos = 0;
                while pos + 1 < buf.len() {
                    if buf[pos] == b'\'' && buf[pos + 1] == b'\'' {
                        // Escaped quote
                        out.try_push_char('\'').ok()?;
                        pos += 2;
                    } else if buf[pos] == b'\'' {
                        // End of string
                        return Some((TomlValue::String(out), &buf[pos + 1..]));
                    } else {
                        out.try_push_char(buf[pos] as char).ok()?;
                        pos += 1;
                    }
                }
                None
            }
            b't' => {
                // true
                if buf.len() >= 4 && &buf[..4] == b"true" {
                    Some((TomlValue::Bool(true), &buf[4..]))
                } else { None }
            }
            b'f' => {
                // false
                if buf.len() >= 5 && &buf[..5] == b"false" {
                    Some((TomlValue::Bool(false), &buf[5..]))
                } else { None }
            }
            b'[' => {
                // Array
                toml_array_parser::<N, M>()(buf)
            }
            b'{' => {
                // Inline table
                toml_inline_table_parser::<N, M>()(buf)
            }
            b'-' | b'0'..=b'9' => {
                // Number or datetime
                toml_number_or_datetime::<N, M>()(buf)
            }
            _ => None,
        }
    }
}

/// TOML array parser.
pub fn toml_array_parser<const N: usize, const M: usize>(
) -> impl Fn(&[u8]) -> Option<(TomlValue<N, M>, &[u8])>
{
    move |buf| {
        if buf.is_empty() || buf[0] != b'[' { return None; }
        let mut buf = &buf[1..];
        let mut arr = BoundedVec::<Box<TomlValue<N, M>>, M>::new();

        // Skip whitespace and newlines
        while let Some(&b) = buf.first() {
            if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' { buf = &buf[1..]; } else { break; }
        }

        // Empty array
        if buf.first() == Some(&b']') {
            return Some((TomlValue::Array(arr), &buf[1..]));
        }

        let value_parser = toml_value::<N, M>();
        loop {
            let (val, rest) = value_parser(buf)?;
            arr.try_push(Box::new(val)).ok()?;
            buf = rest;

            // Skip whitespace, newlines, and commas
            while let Some(&b) = buf.first() {
                if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' || b == b',' {
                    buf = &buf[1..];
                } else {
                    break;
                }
            }

            if buf.first() == Some(&b']') {
                return Some((TomlValue::Array(arr), &buf[1..]));
            }
        }
    }
}

/// TOML inline table parser.
pub fn toml_inline_table_parser<const N: usize, const M: usize>(
) -> impl Fn(&[u8]) -> Option<(TomlValue<N, M>, &[u8])>
{
    move |buf| {
        if buf.is_empty() || buf[0] != b'{' { return None; }
        let mut buf = &buf[1..];
        let mut table = BoundedVec::<(BoundedString<N>, Box<TomlValue<N, M>>), M>::new();

        // Skip whitespace
        while let Some(&b) = buf.first() {
            if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' { buf = &buf[1..]; } else { break; }
        }

        // Empty table
        if buf.first() == Some(&b'}') {
            return Some((TomlValue::InlineTable(table), &buf[1..]));
        }

        let key_parser = toml_bare_key::<N>();
        let value_parser = toml_value::<N, M>();

        loop {
            let (key, rest) = key_parser(buf)?;
            buf = rest;

            // Skip whitespace
            while let Some(&b) = buf.first() {
                if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' { buf = &buf[1..]; } else { break; }
            }

            if buf.first() != Some(&b'=') { return None; }
            buf = &buf[1..];

            // Skip whitespace
            while let Some(&b) = buf.first() {
                if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' { buf = &buf[1..]; } else { break; }
            }

            let (val, rest) = value_parser(buf)?;
            table.try_push((key, Box::new(val))).ok()?;
            buf = rest;

            // Skip whitespace
            while let Some(&b) = buf.first() {
                if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' { buf = &buf[1..]; } else { break; }
            }

            if buf.first() == Some(&b'}') {
                return Some((TomlValue::InlineTable(table), &buf[1..]));
            }
            if buf.first() == Some(&b',') {
                buf = &buf[1..];
                // Skip whitespace after comma
                while let Some(&b) = buf.first() {
                    if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' { buf = &buf[1..]; } else { break; }
                }
                continue;
            }
            return None;
        }
    }
}

/// Parse TOML number or datetime.
pub fn toml_number_or_datetime<const N: usize, const M: usize>(
) -> impl Fn(&[u8]) -> Option<(TomlValue<N, M>, &[u8])>
{
    move |buf| {
        // Try to parse as number first
        let num_parser = number_string::<N>();
        let (num_str, rest) = num_parser(buf)?;

        // Check if it's a datetime (contains 'T' or 'Z' or specific format)
        let num_str_ref = num_str.as_str();
        if num_str_ref.contains('T') || num_str_ref.contains('Z') || num_str_ref.contains(':') {
            Some((TomlValue::Datetime(num_str), rest))
        } else if num_str_ref.contains('.') || num_str_ref.contains('e') || num_str_ref.contains('E') {
            // Float
            let f: f64 = num_str_ref.parse().ok()?;
            Some((TomlValue::Float(f), rest))
        } else {
            // Integer
            let i: i64 = num_str_ref.parse().ok()?;
            Some((TomlValue::Integer(i), rest))
        }
    }
}

/// Parse a TOML table header: [table], [table.sub], [[array]]
pub fn toml_table_header<const N: usize>() -> impl Fn(&[u8]) -> Option<(bool, BoundedString<N>, &[u8])> {
    |buf| {
        if buf.is_empty() || buf[0] != b'[' { return None; }
        let mut buf = &buf[1..];
        let is_array = buf.first() == Some(&b'[');
        if is_array { buf = &buf[1..]; }

        let mut name = BoundedString::<N>::new();
        while let Some(&b) = buf.first() {
            if b == b']' { break; }
            name.try_push_char(b as char).ok()?;
            buf = &buf[1..];
        }
        if buf.is_empty() || buf[0] != b']' { return None; }
        if is_array {
            if buf.len() < 2 || buf[1] != b']' { return None; }
            buf = &buf[2..];
        } else {
            buf = &buf[1..];
        }

        // Skip to end of line
        while let Some(&b) = buf.first() {
            if b == b'\n' { break; }
            buf = &buf[1..];
        }
        if let Some(&b'\n') = buf.first() { buf = &buf[1..]; }

        Some((is_array, name, buf))
    }
}

/// Parse a complete TOML document.
pub fn parse_toml<const N: usize, const M: usize>(
    buf: &[u8],
) -> Option<(BoundedVec<(BoundedString<N>, TomlValue<N, M>), M>, &[u8])> {
    let mut buf = buf;
    let mut table = BoundedVec::<(BoundedString<N>, TomlValue<N, M>), M>::new();

    let key_parser = toml_key::<N>();
    let value_parser = toml_value::<N, M>();

    while !buf.is_empty() {
        // Skip whitespace, comments, and newlines
        while let Some(&b) = buf.first() {
            if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                buf = &buf[1..];
            } else if b == b'#' {
                // Skip comment
                while let Some(&b) = buf.first() {
                    if b == b'\n' { break; }
                    buf = &buf[1..];
                }
            } else {
                break;
            }
        }

        if buf.is_empty() { break; }

        // Check for table header
        if buf[0] == b'[' {
            // Table header - skip for now (simplified)
            while let Some(&b) = buf.first() {
                if b == b'\n' { break; }
                buf = &buf[1..];
            }
            if let Some(&b'\n') = buf.first() { buf = &buf[1..]; }
            continue;
        }

        // Parse key-value
        let (key, rest) = key_parser(buf)?;
        buf = rest;

        // Skip whitespace
        while let Some(&b) = buf.first() {
            if b == b' ' || b == b'\t' { buf = &buf[1..]; } else { break; }
        }

        if buf.first() != Some(&b'=') { return None; }
        buf = &buf[1..];

        // Skip whitespace
        while let Some(&b) = buf.first() {
            if b == b' ' || b == b'\t' { buf = &buf[1..]; } else { break; }
        }

        let (val, rest) = value_parser(buf)?;
        table.try_push((key, val)).ok()?;
        buf = rest;

        // Skip to end of line
        while let Some(&b) = buf.first() {
            if b == b'\n' { break; }
            buf = &buf[1..];
        }
        if let Some(&b'\n') = buf.first() { buf = &buf[1..]; }
    }

    Some((table, buf))
}

/// YAML value type using bounded collections.
#[derive(Debug, Clone, PartialEq)]
pub enum YamlValue<const N: usize, const M: usize> {
    /// YAML null value.
    Null,
    /// YAML boolean value.
    Bool(bool),
    /// YAML integer value.
    Integer(i64),
    /// YAML float value.
    Float(f64),
    /// YAML string value.
    String(BoundedString<N>),
    /// YAML sequence (array) value.
    Sequence(BoundedVec<Box<YamlValue<N, M>>, M>),
    /// YAML mapping (object) value.
    Mapping(BoundedVec<(BoundedString<N>, Box<YamlValue<N, M>>), M>),
}

impl<const N: usize, const M: usize> Default for YamlValue<N, M> {
    fn default() -> Self {
        YamlValue::Null
    }
}

/// YAML value type with dynamic capacity (requires `alloc`).
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
pub enum YamlValueDyn {
    /// YAML null value.
    Null,
    /// YAML boolean value.
    Bool(bool),
    /// YAML integer value.
    Integer(i64),
    /// YAML float value.
    Float(f64),
    /// YAML string value.
    String(BoundedStringDyn),
    /// YAML sequence (array) value.
    Sequence(BoundedVecDyn<YamlValueDyn>),
    /// YAML mapping (object) value.
    Mapping(BoundedVecDyn<(BoundedStringDyn, YamlValueDyn)>),
}

#[cfg(feature = "alloc")]
impl Default for YamlValueDyn {
    fn default() -> Self {
        YamlValueDyn::Null
    }
}

/// Parse a YAML scalar (plain, single-quoted, double-quoted, literal, folded).
pub fn yaml_scalar<const N: usize>() -> impl Fn(&[u8]) -> Option<(BoundedString<N>, &[u8])> {
    |buf| {
        // Skip whitespace
        let mut buf = buf;
        while let Some(&b) = buf.first() {
            if b == b' ' || b == b'\t' { buf = &buf[1..]; } else { break; }
        }

        if buf.is_empty() { return None; }

        match buf[0] {
            b'\'' => {
                // Single-quoted string
                let mut buf = &buf[1..];
                let mut out = BoundedString::<N>::new();
                while let Some(&b) = buf.first() {
                    if b == b'\'' {
                        buf = &buf[1..];
                        if let Some(&b'\'') = buf.first() {
                            // Escaped quote
                            out.try_push_char('\'').ok()?;
                            buf = &buf[1..];
                        } else {
                            // End of string
                            return Some((out, buf));
                        }
                    } else if b == b'\n' {
                        // Newlines are preserved in single-quoted strings
                        out.try_push_char('\n').ok()?;
                        buf = &buf[1..];
                    } else {
                        out.try_push_char(b as char).ok()?;
                        buf = &buf[1..];
                    }
                }
                None
            }
            b'"' => {
                // Double-quoted string (with escapes)
                let parser = escaped_string::<N>(b'"');
                parser(buf)
            }
            b'|' | b'>' => {
                // Literal (|) or folded (>) block scalar
                let is_literal = buf[0] == b'|';
                let mut buf = &buf[1..];
                
                // Skip chomping indicator (+, -) and indentation
                while let Some(&b) = buf.first() {
                    if b == b'+' || b == b'-' || (b >= b'0' && b <= b'9') {
                        buf = &buf[1..];
                    } else if b == b' ' || b == b'\t' {
                        buf = &buf[1..];
                    } else {
                        break;
                    }
                }
                
                if buf.first() != Some(&b'\n') { return None; }
                buf = &buf[1..]; // skip newline
                
                let mut out = BoundedString::<N>::new();
                while let Some(&b) = buf.first() {
                    if b == b'\n' {
                        if is_literal {
                            out.try_push_char('\n').ok()?;
                        } else {
                            // Folded: replace single newline with space, keep double newlines
                            let next = buf.get(1);
                            if next == Some(&b'\n') {
                                out.try_push_char('\n').ok()?;
                                out.try_push_char('\n').ok()?;
                                buf = &buf[2..];
                                continue;
                            } else {
                                out.try_push_char(' ').ok()?;
                            }
                        }
                        buf = &buf[1..];
                    } else {
                        out.try_push_char(b as char).ok()?;
                        buf = &buf[1..];
                    }
                }
                Some((out, buf))
            }
            _ => {
                // Plain scalar (unquoted)
                let mut out = BoundedString::<N>::new();
                let mut pos = 0;
                while pos < buf.len() {
                    let b = buf[pos];
                    // Plain scalars end at whitespace, colon, comma, brackets, etc.
                    if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' 
                        || b == b':' || b == b',' || b == b'[' || b == b']' 
                        || b == b'{' || b == b'}' || b == b'#' || b == b'&' 
                        || b == b'*' || b == b'!' || b == b'|' || b == b'>'
                        || b == b'\'' || b == b'"' {
                        break;
                    }
                    out.try_push_char(b as char).ok()?;
                    pos += 1;
                }
                if out.len() == 0 { return None; }
                Some((out, &buf[pos..]))
            }
        }
    }
}

/// Parse a YAML sequence (block style with - or flow style with [a, b]).
pub fn yaml_sequence<const N: usize, const M: usize>(
) -> impl Fn(&[u8]) -> Option<(YamlValue<N, M>, &[u8])>
{
    move |buf| {
        // Skip whitespace
        let mut buf = buf;
        while let Some(&b) = buf.first() {
            if b == b' ' || b == b'\t' { buf = &buf[1..]; } else { break; }
        }

        if buf.is_empty() { return None; }

        if buf[0] == b'[' {
            // Flow style sequence
            let mut buf = &buf[1..];
            let mut seq = BoundedVec::<Box<YamlValue<N, M>>, M>::new();
            
            // Skip whitespace
            while let Some(&b) = buf.first() {
                if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' { buf = &buf[1..]; } else { break; }
            }
            
            if buf.first() == Some(&b']') {
                return Some((YamlValue::Sequence(seq), &buf[1..]));
            }
            
            let value_parser = yaml_value::<N, M>();
            loop {
                let (val, rest) = value_parser(buf)?;
                seq.try_push(Box::new(val)).ok()?;
                buf = rest;
                
                // Skip whitespace
                while let Some(&b) = buf.first() {
                    if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' { buf = &buf[1..]; } else { break; }
                }
                
                if buf.first() == Some(&b']') {
                    return Some((YamlValue::Sequence(seq), &buf[1..]));
                }
                if buf.first() == Some(&b',') {
                    buf = &buf[1..];
                    // Skip whitespace after comma
                    while let Some(&b) = buf.first() {
                        if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' { buf = &buf[1..]; } else { break; }
                    }
                    continue;
                }
                return None;
            }
        } else if buf[0] == b'-' {
            // Block style sequence
            let mut seq = BoundedVec::<Box<YamlValue<N, M>>, M>::new();
            
            loop {
                // Skip whitespace and newlines
                while let Some(&b) = buf.first() {
                    if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' { buf = &buf[1..]; } else { break; }
                }
                
                if buf.is_empty() || buf[0] != b'-' { break; }
                buf = &buf[1..]; // skip '-'
                
                // Skip whitespace after '-'
                while let Some(&b) = buf.first() {
                    if b == b' ' || b == b'\t' { buf = &buf[1..]; } else { break; }
                }
                
                let value_parser = yaml_value::<N, M>();
                let (val, rest) = value_parser(buf)?;
                seq.try_push(Box::new(val)).ok()?;
                buf = rest;
            }
            
            Some((YamlValue::Sequence(seq), buf))
        } else {
            None
        }
    }
}

/// Parse a YAML mapping (block style with key: value or flow style with {k: v}).
pub fn yaml_mapping<const N: usize, const M: usize>(
) -> impl Fn(&[u8]) -> Option<(YamlValue<N, M>, &[u8])>
{
    move |buf| {
        // Skip whitespace
        let mut buf = buf;
        while let Some(&b) = buf.first() {
            if b == b' ' || b == b'\t' { buf = &buf[1..]; } else { break; }
        }

        if buf.is_empty() { return None; }

        if buf[0] == b'{' {
            // Flow style mapping
            let mut buf = &buf[1..];
            let mut map = BoundedVec::<(BoundedString<N>, Box<YamlValue<N, M>>), M>::new();
            
            // Skip whitespace
            while let Some(&b) = buf.first() {
                if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' { buf = &buf[1..]; } else { break; }
            }
            
            if buf.first() == Some(&b'}') {
                return Some((YamlValue::Mapping(map), &buf[1..]));
            }
            
            let key_parser = yaml_scalar::<N>();
            let value_parser = yaml_value::<N, M>();
            loop {
                let (key, rest) = key_parser(buf)?;
                buf = rest;
                
                // Skip whitespace
                while let Some(&b) = buf.first() {
                    if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' { buf = &buf[1..]; } else { break; }
                }
                
                if buf.first() != Some(&b':') { return None; }
                buf = &buf[1..];
                
                // Skip whitespace after colon
                while let Some(&b) = buf.first() {
                    if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' { buf = &buf[1..]; } else { break; }
                }
                
                let (val, rest) = value_parser(buf)?;
                map.try_push((key, Box::new(val))).ok()?;
                buf = rest;
                
                // Skip whitespace
                while let Some(&b) = buf.first() {
                    if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' { buf = &buf[1..]; } else { break; }
                }
                
                if buf.first() == Some(&b'}') {
                    return Some((YamlValue::Mapping(map), &buf[1..]));
                }
                if buf.first() == Some(&b',') {
                    buf = &buf[1..];
                    // Skip whitespace after comma
                    while let Some(&b) = buf.first() {
                        if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' { buf = &buf[1..]; } else { break; }
                    }
                    continue;
                }
                return None;
            }
        } else {
            // Block style mapping
            let mut map = BoundedVec::<(BoundedString<N>, Box<YamlValue<N, M>>), M>::new();
            
            loop {
                // Skip whitespace and newlines
                while let Some(&b) = buf.first() {
                    if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' { buf = &buf[1..]; } else { break; }
                }
                
                if buf.is_empty() { break; }
                
                // Check for end of mapping (indentation decrease or document end)
                // Simplified: just check if next non-whitespace is not a key
                
                let key_parser = yaml_scalar::<N>();
                let (key, rest) = match key_parser(buf) {
                    Some((k, r)) => (k, r),
                    None => break,
                };
                buf = rest;
                
                // Skip whitespace
                while let Some(&b) = buf.first() {
                    if b == b' ' || b == b'\t' { buf = &buf[1..]; } else { break; }
                }
                
                if buf.first() != Some(&b':') { return None; }
                buf = &buf[1..];
                
                // Skip whitespace after colon
                while let Some(&b) = buf.first() {
                    if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' { buf = &buf[1..]; } else { break; }
                }
                
                let value_parser = yaml_value::<N, M>();
                let (val, rest) = value_parser(buf)?;
                map.try_push((key, Box::new(val))).ok()?;
                buf = rest;
            }
            
            Some((YamlValue::Mapping(map), buf))
        }
    }
}

/// Parse a YAML value (scalar, sequence, mapping).
pub fn yaml_value<const N: usize, const M: usize>(
) -> impl Fn(&[u8]) -> Option<(YamlValue<N, M>, &[u8])>
{
    move |buf| {
        // Skip whitespace
        let mut buf = buf;
        while let Some(&b) = buf.first() {
            if b == b' ' || b == b'\t' { buf = &buf[1..]; } else { break; }
        }

        if buf.is_empty() { return None; }

        match buf[0] {
            b'n' => {
                // null or ~
                if buf.len() >= 4 && &buf[..4] == b"null" {
                    Some((YamlValue::Null, &buf[4..]))
                } else if buf.len() >= 1 && buf[0] == b'~' {
                    Some((YamlValue::Null, &buf[1..]))
                } else { None }
            }
            b't' => {
                // true
                if buf.len() >= 4 && &buf[..4] == b"true" {
                    Some((YamlValue::Bool(true), &buf[4..]))
                } else { None }
            }
            b'f' => {
                // false
                if buf.len() >= 5 && &buf[..5] == b"false" {
                    Some((YamlValue::Bool(false), &buf[5..]))
                } else { None }
            }
            b'\'' | b'"' | b'|' | b'>' => {
                // String (single-quoted, double-quoted, literal, folded)
                let parser = yaml_scalar::<N>();
                parser(buf).map(|(s, rest)| (YamlValue::String(s), rest))
            }
            b'[' => {
                // Flow sequence
                yaml_sequence::<N, M>()(buf)
            }
            b'-' => {
                // Block sequence
                yaml_sequence::<N, M>()(buf)
            }
            b'{' => {
                // Flow mapping
                yaml_mapping::<N, M>()(buf)
            }
            _ => {
                // Plain scalar (could be number, bool, null, or string)
                // Try number first
                if buf[0] == b'-' || (buf[0] >= b'0' && buf[0] <= b'9') {
                    let num_parser = number_string::<N>();
                    let (num_str, rest) = num_parser(buf)?;
                    let num_str_ref = num_str.as_str();
                    if num_str_ref.contains('.') || num_str_ref.contains('e') || num_str_ref.contains('E') {
                        let f: f64 = num_str_ref.parse().ok()?;
                        Some((YamlValue::Float(f), rest))
                    } else {
                        let i: i64 = num_str_ref.parse().ok()?;
                        Some((YamlValue::Integer(i), rest))
                    }
                } else {
                    // Plain string
                    let parser = yaml_scalar::<N>();
                    parser(buf).map(|(s, rest)| (YamlValue::String(s), rest))
                }
            }
        }
    }
}

/// Parse YAML tag (!tag, !!tag).
pub fn yaml_tag<const N: usize>() -> impl Fn(&[u8]) -> Option<(BoundedString<N>, &[u8])> {
    |buf| {
        if buf.is_empty() || buf[0] != b'!' { return None; }
        let mut buf = &buf[1..];
        let mut out = BoundedString::<N>::new();
        while let Some(&b) = buf.first() {
            if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' || b == b',' || b == b'[' || b == b']' || b == b'{' || b == b'}' {
                break;
            }
            out.try_push_char(b as char).ok()?;
            buf = &buf[1..];
        }
        Some((out, buf))
    }
}

/// Parse YAML anchor (&anchor).
pub fn yaml_anchor<const N: usize>() -> impl Fn(&[u8]) -> Option<(BoundedString<N>, &[u8])> {
    |buf| {
        if buf.is_empty() || buf[0] != b'&' { return None; }
        let mut buf = &buf[1..];
        let mut out = BoundedString::<N>::new();
        while let Some(&b) = buf.first() {
            if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' || b == b',' || b == b'[' || b == b']' || b == b'{' || b == b'}' {
                break;
            }
            out.try_push_char(b as char).ok()?;
            buf = &buf[1..];
        }
        Some((out, buf))
    }
}

/// Parse YAML alias (*alias).
pub fn yaml_alias<const N: usize>() -> impl Fn(&[u8]) -> Option<(BoundedString<N>, &[u8])> {
    |buf| {
        if buf.is_empty() || buf[0] != b'*' { return None; }
        let mut buf = &buf[1..];
        let mut out = BoundedString::<N>::new();
        while let Some(&b) = buf.first() {
            if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' || b == b',' || b == b'[' || b == b']' || b == b'{' || b == b'}' {
                break;
            }
            out.try_push_char(b as char).ok()?;
            buf = &buf[1..];
        }
        Some((out, buf))
    }
}

/// Parse a complete YAML document.
pub fn parse_yaml<const N: usize, const M: usize>(
    buf: &[u8],
) -> Option<(YamlValue<N, M>, &[u8])> {
    // Skip leading whitespace and newlines
    let mut buf = buf;
    while let Some(&b) = buf.first() {
        if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
            buf = &buf[1..];
        } else {
            break;
        }
    }

    if buf.is_empty() {
        return None;
    }

    // Check for top-level block mapping (key: value at start of document)
    if buf.iter().position(|&b| b == b':').is_some() {
        // Check if the first non-whitespace char looks like a key start
        let first_non_ws = buf.iter().find(|&&b| b != b' ' && b != b'\t' && b != b'\n' && b != b'\r');
        if let Some(&first) = first_non_ws {
            // If it starts with a valid key character (alphanumeric, -, _, etc.) followed by colon
            if (first.is_ascii_alphanumeric() || first == b'-' || first == b'_') {
                return yaml_mapping::<N, M>()(buf);
            }
        }
    }

    let parser = yaml_value::<N, M>();
    parser(buf)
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

    #[test]
    #[cfg(feature = "alloc")]
    fn test_yaml_parsing() {
        use crate::combinator::{parse_yaml, yaml_mapping, yaml_value, YamlValue};
        
        // Test 1: Simple mapping
        let yaml1 = b"name: Alice\nage: 30";
        let (value, _rest) = parse_yaml::<64, 16>(yaml1).expect("Failed to parse simple YAML");
        assert!(matches!(value, YamlValue::Mapping(_)));
        
        // Test 2: yaml_mapping directly
        let yaml2 = b"name: Alice\nage: 30";
        let parser = yaml_mapping::<64, 16>();
        let (value, _rest) = parser(yaml2).expect("Failed to parse YAML mapping");
        assert!(matches!(value, YamlValue::Mapping(_)));
        
        // Test 3: Flow mapping
        let yaml4 = b"{name: Alice, age: 30}";
        let (value, _rest) = parse_yaml::<64, 16>(yaml4).expect("Failed to parse flow YAML");
        assert!(matches!(value, YamlValue::Mapping(_)));
        
        // Test 5: Sequence
        let yaml5 = b"[1, 2, 3]";
        let (value, _rest) = parse_yaml::<64, 16>(yaml5).expect("Failed to parse sequence");
        assert!(matches!(value, YamlValue::Sequence(_)));
        
        // Test 6: Block sequence
        let yaml6 = b"- a\n- b\n- c";
        let (value, _rest) = parse_yaml::<64, 16>(yaml6).expect("Failed to parse block sequence");
        assert!(matches!(value, YamlValue::Sequence(_)));
        
        // Test 7: Scalar values
        let yaml7 = b"hello";
        let (value, _rest) = parse_yaml::<64, 16>(yaml7).expect("Failed to parse scalar");
        assert!(matches!(value, YamlValue::String(_)));
        
        let yaml8 = b"42";
        let (value, _rest) = parse_yaml::<64, 16>(yaml8).expect("Failed to parse integer");
        assert!(matches!(value, YamlValue::Integer(42)));
        
        let yaml9 = b"3.14";
        let (value, _rest) = parse_yaml::<64, 16>(yaml9).expect("Failed to parse float");
        assert!(matches!(value, YamlValue::Float(f) if (f - 3.14).abs() < 0.01));
        
        let yaml10 = b"true";
        let (value, _rest) = parse_yaml::<64, 16>(yaml10).expect("Failed to parse bool");
        assert!(matches!(value, YamlValue::Bool(true)));
        
        let yaml11 = b"null";
        let (value, _rest) = parse_yaml::<64, 16>(yaml11).expect("Failed to parse null");
        assert!(matches!(value, YamlValue::Null));
    }
}
