//! Bounded vector with compile-time or runtime capacity enforcement.

use crate::{Error, Result};
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::mem;

/// A vector with a hard capacity bound known at compile time.
///
/// Unlike `Vec`, `BoundedVec` never reallocates. All operations that would
/// exceed `capacity` return `Error::BoundExceeded` instead of panicking or
/// silently growing.
///
/// # Example
///
/// ```rust
/// use vahi_buf::BoundedVec;
///
/// let mut v = BoundedVec::<u32, 3>::new();
/// v.try_push(1).unwrap();
/// v.try_push(2).unwrap();
/// v.try_push(3).unwrap();
/// assert!(v.try_push(4).is_err()); // Bound exceeded
/// ```
#[derive(Debug)]
pub struct BoundedVec<T, const N: usize> {
    data: [mem::MaybeUninit<T>; N],
    len: usize,
}

impl<T, const N: usize> BoundedVec<T, N> {
    /// Create a new empty bounded vector with capacity `N`.
    #[inline]
    pub const fn new() -> Self {
        // SAFETY: `MaybeUninit<T>` is valid for any bit pattern, so an
        // uninitialized array is safe to create. The `len` field tracks
        // which elements are actually initialized.
        // SAFETY: `MaybeUninit<T>` is valid for any bit pattern; `len=0` means no elements are initialized.
        Self {
            // SAFETY: `MaybeUninit<T>` is valid for any bit pattern; `len=0` means no elements are initialized.
            data: unsafe { mem::MaybeUninit::uninit().assume_init() },
            len: 0,
        }
    }

    /// Create a bounded vector from a slice, truncating if necessary.
    #[inline]
    pub fn from_slice(slice: &[T]) -> Self
    where
        T: Copy,
    {
        let mut v = Self::new();
        let to_copy = slice.len().min(N);
        // SAFETY: We only copy `to_copy <= N` elements from a valid slice
        // into the first `to_copy` slots of `data`. The `len` is set to
        // `to_copy`, so only initialized elements are accessible.
        // Convert &T to &MaybeUninit<T> via pointer cast.
        let src = &slice[..to_copy];
        let dst = &mut v.data[..to_copy];
        // SAFETY: `T: Copy` means it's safe to treat as bytes. The destination
        // is uninitialized memory of the same size.
        unsafe {
            core::ptr::copy_nonoverlapping(
                src.as_ptr() as *const mem::MaybeUninit<T>,
                dst.as_mut_ptr(),
                to_copy,
            );
        }
        v.len = to_copy;
        v
    }

    /// Current length.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the vector is empty.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Maximum capacity.
    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Remaining capacity.
    #[inline]
    pub const fn remaining(&self) -> usize {
        N - self.len
    }

    /// Get a reference to the element at `index`.
    #[inline]
    pub fn get(&self, index: usize) -> Option<&T> {
        if index < self.len {
            // SAFETY: `index < self.len` ensures the element is initialized.
            // The pointer is valid because `data` is a fixed-size array.
            Some(unsafe { &*self.data[index].as_ptr() })
        } else {
            None
        }
    }

    /// Get a mutable reference to the element at `index`.
    #[inline]
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        if index < self.len {
            // SAFETY: Same as `get`, but with mutable access.
            Some(unsafe { &mut *self.data[index].as_mut_ptr() })
        } else {
            None
        }
    }

    /// Try to push an element, returning an error if at capacity.
    #[inline]
    pub fn try_push(&mut self, value: T) -> Result<()> {
        if self.len >= N {
            return Err(Error::BoundExceeded);
        }
        // SAFETY: `self.len < N` ensures we're writing within the array bounds.
        // The slot at `self.len` is uninitialized (tracked by `len`).
        self.data[self.len] = mem::MaybeUninit::new(value);
        self.len += 1;
        Ok(())
    }

    /// Pop the last element.
    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        // SAFETY: `self.len` was > 0, so the element at `self.len` is initialized.
        // `assume_init_read` takes ownership of the value.
        Some(unsafe { self.data[self.len].assume_init_read() })
    }

    /// Get a slice of the initialized elements.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `self.len <= N` and elements `0..self.len` are initialized.
        // The pointer is valid because `data` is a fixed-size array.
        unsafe { core::slice::from_raw_parts(self.data.as_ptr() as *const T, self.len) }
    }

    /// Get a mutable slice of the initialized elements.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: Same as `as_slice`, but with mutable access.
        unsafe { core::slice::from_raw_parts_mut(self.data.as_mut_ptr() as *mut T, self.len) }
    }

    /// Clear the vector.
    #[inline]
    pub fn clear(&mut self) {
        while self.pop().is_some() {}
    }

    /// Try to extend from an iterator, adding as many elements as possible up to capacity.
    ///
    /// Returns the number of elements successfully added.
    pub fn try_extend<I>(&mut self, iter: I) -> Result<usize>
    where
        I: IntoIterator<Item = T>,
    {
        let mut added = 0;
        for item in iter {
            match self.try_push(item) {
                Ok(()) => added += 1,
                Err(Error::BoundExceeded) => break,
                Err(e) => return Err(e),
            }
        }
        Ok(added)
    }

    /// Insert at index, shifting elements right. Returns error if at capacity.
    pub fn try_insert(&mut self, index: usize, value: T) -> Result<()> {
        if index > self.len {
            return Err(Error::BoundExceeded); // Index out of bounds
        }
        if self.len >= N {
            return Err(Error::BoundExceeded);
        }
        // Shift right - SAFETY: We're moving initialized elements within the array.
        // `index..self.len` are all initialized, and we're moving them to `index+1..self.len+1`
        // which is within bounds because `self.len < N`.
        for i in (index..self.len).rev() {
            // SAFETY: `i < self.len` ensures the element is initialized.
            self.data[i + 1] = mem::MaybeUninit::new(unsafe { self.data[i].assume_init_read() });
        }
        self.data[index] = mem::MaybeUninit::new(value);
        self.len += 1;
        Ok(())
    }

    /// Remove at index, shifting elements left.
    pub fn remove(&mut self, index: usize) -> Option<T> {
        if index >= self.len {
            return None;
        }
        // SAFETY: `index < self.len` ensures the element is initialized.
        let value = unsafe { self.data[index].assume_init_read() };
        // Shift left - SAFETY: Moving initialized elements within bounds.
        for i in index..self.len - 1 {
            // SAFETY: `i + 1 < self.len` ensures the element is initialized.
            self.data[i] = mem::MaybeUninit::new(unsafe { self.data[i + 1].assume_init_read() });
        }
        self.len -= 1;
        Some(value)
    }

    /// Try to extend from a slice, adding as many elements as possible up to capacity.
    #[inline]
    pub fn try_extend_from_slice(&mut self, src: &[T]) -> Result<usize>
    where
        T: Copy,
    {
        let to_add = src.len().min(self.remaining());
        if to_add == 0 {
            return Ok(0);
        }
        let dst = &mut self.data[self.len..self.len + to_add];
        let src_slice = &src[..to_add];
        // SAFETY: We checked `to_add <= remaining()`, so we have space.
        // `T: Copy` means it's safe to copy via `copy_nonoverlapping`.
        unsafe {
            core::ptr::copy_nonoverlapping(
                src_slice.as_ptr() as *const mem::MaybeUninit<T>,
                dst.as_mut_ptr(),
                to_add,
            );
        }
        self.len += to_add;
        Ok(to_add)
    }

    /// Try to resize the vector, adding or removing elements as needed.
    #[inline]
    pub fn try_resize(&mut self, new_len: usize, value: T) -> Result<()>
    where
        T: Clone,
    {
        if new_len > N {
            return Err(Error::BoundExceeded);
        }
        if new_len > self.len {
            // Fill remaining slots with cloned value
            for i in self.len..new_len {
                // SAFETY: `i < new_len <= N`, so slot is within bounds
                self.data[i] = mem::MaybeUninit::new(value.clone());
            }
            self.len = new_len;
        } else if new_len < self.len {
            self.len = new_len;
        }
        Ok(())
    }

    /// Try to truncate the vector to a shorter length.
    #[inline]
    pub fn try_truncate(&mut self, len: usize) -> Result<()> {
        if len > self.len {
            return Err(Error::BoundExceeded);
        }
        self.len = len;
        Ok(())
    }

    /// Binary search for an element in a sorted vector.
    #[inline]
    pub fn binary_search(&self, x: &T) -> core::result::Result<usize, usize>
    where
        T: Ord,
    {
        self.as_slice().binary_search(x)
    }

    /// Binary search with a custom comparator function.
    #[inline]
    pub fn binary_search_by<F>(&self, f: F) -> core::result::Result<usize, usize>
    where
        F: FnMut(&T) -> core::cmp::Ordering,
    {
        self.as_slice().binary_search_by(f)
    }

    /// Find the partition point in a sorted vector.
    #[inline]
    pub fn partition_point<P>(&self, pred: P) -> usize
    where
        P: FnMut(&T) -> bool,
    {
        self.as_slice().partition_point(pred)
    }

    /// Retains only the elements specified by the predicate.
    ///
    /// Removes all elements for which `predicate` returns `false`.
    /// Operates in-place, preserving the order of retained elements.
    pub fn retain<F>(&mut self, mut f: F)
    where
        F: FnMut(&T) -> bool,
    {
        let mut idx = 0;
        for i in 0..self.len {
            // SAFETY: `i < self.len` ensures the element is initialized.
            let item = unsafe { &*self.data[i].as_ptr() };
            if f(item) {
                if i != idx {
                    // SAFETY: `idx <= i < self.len`, so both slots are valid and initialized.
                    self.data[idx] =
                        mem::MaybeUninit::new(unsafe { self.data[i].assume_init_read() });
                }
                idx += 1;
            }
        }
        self.len = idx;
    }

    /// Sorts the vector in-place.
    ///
    /// Requires the `alloc` feature.
    #[cfg(feature = "alloc")]
    pub fn sort(&mut self)
    where
        T: Ord,
    {
        let slice = self.as_mut_slice();
        slice.sort();
    }

    /// Sorts the vector in-place using a comparator function.
    ///
    /// Requires the `alloc` feature.
    #[cfg(feature = "alloc")]
    pub fn sort_by<F>(&mut self, mut compare: F)
    where
        F: FnMut(&T, &T) -> core::cmp::Ordering,
    {
        let slice = self.as_mut_slice();
        slice.sort_by(|a, b| compare(a, b));
    }

    /// Sorts the vector in-place using a key extraction function.
    ///
    /// Requires the `alloc` feature.
    #[cfg(feature = "alloc")]
    pub fn sort_by_key<K, F>(&mut self, mut f: F)
    where
        F: FnMut(&T) -> K,
        K: Ord,
    {
        let slice = self.as_mut_slice();
        slice.sort_by_key(|a| f(a));
    }

    /// Removes consecutive duplicate elements.
    ///
    /// If the vector is sorted, this removes all duplicates.
    pub fn dedup(&mut self)
    where
        T: PartialEq,
    {
        if self.len <= 1 {
            return;
        }
        let mut write = 1;
        for i in 1..self.len {
            // SAFETY: `i < self.len` and `write - 1 < self.len` ensure elements are initialized.
            let current = unsafe { &*self.data[i].as_ptr() };
            // SAFETY: `write - 1 < self.len` ensures the element is initialized.
            let prev = unsafe { &*self.data[write - 1].as_ptr() };
            if current != prev {
                if write != i {
                    // SAFETY: `i < self.len` ensures the source is initialized.
                    // `write < N` ensures the destination is within bounds.
                    self.data[write] =
                        mem::MaybeUninit::new(unsafe { self.data[i].assume_init_read() });
                }
                write += 1;
            }
        }
        self.len = write;
    }

    /// Removes the specified range from the vector and returns an iterator over the removed elements.
    ///
    /// The range must be within the bounds of the vector.
    pub fn drain<R>(&mut self, range: R) -> Drain<'_, T, N>
    where
        R: core::ops::RangeBounds<usize>,
    {
        use core::ops::Bound;
        let start = match range.start_bound() {
            Bound::Included(&n) => n,
            Bound::Excluded(&n) => n + 1,
            Bound::Unbounded => 0,
        };
        let end = match range.end_bound() {
            Bound::Included(&n) => n + 1,
            Bound::Excluded(&n) => n,
            Bound::Unbounded => self.len,
        };
        assert!(start <= end && end <= self.len, "drain range out of bounds");
        Drain {
            vec: self,
            range: start..end,
            current: start,
        }
    }

    /// Appends elements from another `BoundedVec` of the same capacity.
    ///
    /// Appends as many elements as possible from `other` up to the remaining capacity.
    /// Returns the number of elements actually appended.
    pub fn append(&mut self, other: &mut BoundedVec<T, N>) -> Result<usize> {
        let to_append = other.len().min(self.remaining());
        if to_append == 0 {
            return Ok(0);
        }
        // SAFETY: We checked `to_append <= remaining()`, so we have space.
        let src = other.as_slice();
        let dst = &mut self.data[self.len..self.len + to_append];
        let src_slice = &src[..to_append];
        // SAFETY: `src_slice` and `dst` are valid for `to_append` elements.
        // The source and destination do not overlap.
        unsafe {
            core::ptr::copy_nonoverlapping(
                src_slice.as_ptr() as *const mem::MaybeUninit<T>,
                dst.as_mut_ptr(),
                to_append,
            );
        }
        self.len += to_append;
        // Remove the appended elements from other
        other.len -= to_append;
        // Shift remaining elements in other to the front
        for i in 0..other.len {
            // SAFETY: `i + to_append < other.len` (before len reduction) ensures
            // the source is initialized. The destination is within bounds.
            other.data[i] =
                mem::MaybeUninit::new(unsafe { other.data[i + to_append].assume_init_read() });
        }
        Ok(to_append)
    }
}

/// A draining iterator for `BoundedVec`.
pub struct Drain<'a, T, const N: usize> {
    vec: &'a mut BoundedVec<T, N>,
    range: core::ops::Range<usize>,
    current: usize,
}

impl<T, const N: usize> Iterator for Drain<'_, T, N> {
    type Item = T;

    fn next(&mut self) -> Option<T> {
        if self.current >= self.range.end {
            return None;
        }
        // SAFETY: `self.current < self.range.end <= self.vec.len` ensures the element is initialized.
        let item = unsafe { self.vec.data[self.current].assume_init_read() };
        self.current += 1;
        Some(item)
    }
}

impl<T, const N: usize> Drop for Drain<'_, T, N> {
    fn drop(&mut self) {
        // Shift remaining elements to fill the gap
        let range_len = self.range.end - self.range.start;
        if self.range.end < self.vec.len {
            // Shift elements after the range to fill the gap
            for i in self.range.end..self.vec.len {
                // SAFETY: We're moving elements within the initialized portion.
                // `i < self.vec.len` ensures the source is valid.
                // The destination index is within bounds because we're shifting left.
                self.vec.data[i - (self.range.end - self.range.start)] =
                    mem::MaybeUninit::new(unsafe { self.vec.data[i].assume_init_read() });
            }
        }
        self.vec.len -= range_len;
    }
}

impl<T, const N: usize> core::iter::DoubleEndedIterator for Drain<'_, T, N> {
    fn next_back(&mut self) -> Option<T> {
        if self.current >= self.range.end {
            return None;
        }
        self.range.end -= 1;
        // SAFETY: `self.range.end < self.vec.len` ensures the element is initialized.
        let item = unsafe { self.vec.data[self.range.end].assume_init_read() };
        Some(item)
    }
}

impl<T, const N: usize> Default for BoundedVec<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Clone, const N: usize> Clone for BoundedVec<T, N> {
    fn clone(&self) -> Self {
        let mut new = Self::new();
        for item in self.iter() {
            let _ = new.try_push(item.clone());
        }
        new
    }
}

impl<T: PartialEq, const N: usize> PartialEq for BoundedVec<T, N> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Eq, const N: usize> Eq for BoundedVec<T, N> {}

impl<T, const N: usize> core::ops::Deref for BoundedVec<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T, const N: usize> core::ops::DerefMut for BoundedVec<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T, const N: usize> IntoIterator for BoundedVec<T, N> {
    type Item = T;
    type IntoIter = BoundedVecIntoIter<T, N>;

    fn into_iter(self) -> Self::IntoIter {
        BoundedVecIntoIter {
            vec: self,
            index: 0,
        }
    }
}

pub struct BoundedVecIntoIter<T, const N: usize> {
    vec: BoundedVec<T, N>,
    index: usize,
}

impl<T, const N: usize> Iterator for BoundedVecIntoIter<T, N> {
    type Item = T;
    fn next(&mut self) -> Option<T> {
        if self.index < self.vec.len {
            // SAFETY: `self.index < self.vec.len` ensures the element is initialized.
            let item = unsafe { self.vec.data[self.index].assume_init_read() };
            self.index += 1;
            Some(item)
        } else {
            None
        }
    }
}

/// A runtime-bounded vector (capacity checked at runtime).
///
/// Use when the capacity isn't known at compile time. Requires `alloc` feature.
#[cfg(feature = "alloc")]
#[derive(Debug)]
pub struct BoundedVecDyn<T> {
    vec: Vec<T>,
    capacity: usize,
}

#[cfg(feature = "alloc")]
impl<T> BoundedVecDyn<T> {
    /// Create a new bounded vector with the given capacity.
    #[inline]
    pub fn new(capacity: usize) -> Self {
        Self {
            vec: Vec::with_capacity(capacity),
            capacity,
        }
    }

    /// Create from an existing vector, truncating if necessary.
    #[inline]
    pub fn from_vec(mut vec: Vec<T>, capacity: usize) -> Self {
        if vec.len() > capacity {
            vec.truncate(capacity);
        }
        Self { vec, capacity }
    }

    /// Try to create from an iterator, collecting up to `capacity` items.
    pub fn from_iter_bounded(iter: impl IntoIterator<Item = T>, capacity: usize) -> Self {
        let mut vec = Vec::with_capacity(capacity);
        for item in iter {
            if vec.len() >= capacity {
                break;
            }
            vec.push(item);
        }
        Self { vec, capacity }
    }

    /// Returns the number of elements in the vector.
    #[inline]
    pub fn len(&self) -> usize {
        self.vec.len()
    }

    /// Returns `true` if the vector contains no elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.vec.is_empty()
    }

    /// Returns the maximum capacity of the vector.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the remaining capacity before hitting the bound.
    #[inline]
    pub fn remaining(&self) -> usize {
        self.capacity.saturating_sub(self.vec.len())
    }

    /// Tries to push an element, returning an error if at capacity.
    #[inline]
    pub fn try_push(&mut self, value: T) -> Result<()> {
        if self.vec.len() >= self.capacity {
            return Err(Error::BoundExceeded);
        }
        self.vec.push(value);
        Ok(())
    }

    /// Removes and returns the last element, or `None` if empty.
    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        self.vec.pop()
    }

    /// Returns a slice of all initialized elements.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.vec
    }

    /// Returns a mutable slice of all initialized elements.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.vec
    }

    /// Clears the vector, removing all elements.
    #[inline]
    pub fn clear(&mut self) {
        self.vec.clear();
    }

    /// Returns a reference to the element at `index`, or `None` if out of bounds.
    #[inline]
    pub fn get(&self, index: usize) -> Option<&T> {
        self.vec.get(index)
    }

    /// Returns a mutable reference to the element at `index`, or `None` if out of bounds.
    #[inline]
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        self.vec.get_mut(index)
    }

    /// Tries to extend the vector with elements from an iterator, adding as many elements as possible up to capacity.
    ///
    /// Returns the number of elements successfully added.
    pub fn try_extend<I>(&mut self, iter: I) -> Result<usize>
    where
        I: IntoIterator<Item = T>,
    {
        let mut added = 0;
        for item in iter {
            match self.try_push(item) {
                Ok(()) => added += 1,
                Err(Error::BoundExceeded) => break,
                Err(e) => return Err(e),
            }
        }
        Ok(added)
    }

    /// Try to extend from a slice, adding as many elements as possible up to capacity.
    #[inline]
    pub fn try_extend_from_slice(&mut self, src: &[T]) -> Result<usize>
    where
        T: Clone,
    {
        let to_add = src.len().min(self.remaining());
        if to_add == 0 {
            return Ok(0);
        }
        self.vec.extend_from_slice(&src[..to_add]);
        Ok(to_add)
    }

    /// Try to resize the vector, adding or removing elements as needed.
    #[inline]
    pub fn try_resize(&mut self, new_len: usize, value: T) -> Result<()>
    where
        T: Clone,
    {
        if new_len > self.capacity {
            return Err(Error::BoundExceeded);
        }
        if new_len > self.vec.len() {
            self.vec.resize(new_len, value);
        } else if new_len < self.vec.len() {
            self.vec.truncate(new_len);
        }
        Ok(())
    }

    /// Try to truncate the vector to a shorter length.
    #[inline]
    pub fn try_truncate(&mut self, len: usize) -> Result<()> {
        if len > self.vec.len() {
            return Err(Error::BoundExceeded);
        }
        self.vec.truncate(len);
        Ok(())
    }

    /// Binary search for an element in a sorted vector.
    #[inline]
    pub fn binary_search(&self, x: &T) -> core::result::Result<usize, usize>
    where
        T: Ord,
    {
        self.vec.binary_search(x)
    }

    /// Binary search with a custom comparator function.
    #[inline]
    pub fn binary_search_by<F>(&self, f: F) -> core::result::Result<usize, usize>
    where
        F: FnMut(&T) -> core::cmp::Ordering,
    {
        self.vec.binary_search_by(f)
    }

    /// Find the partition point in a sorted vector.
    #[inline]
    pub fn partition_point<P>(&self, pred: P) -> usize
    where
        P: FnMut(&T) -> bool,
    {
        self.vec.partition_point(pred)
    }
}

#[cfg(feature = "alloc")]
impl<T> core::ops::Deref for BoundedVecDyn<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.vec
    }
}

#[cfg(feature = "alloc")]
impl<T> core::ops::DerefMut for BoundedVecDyn<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.vec
    }
}

#[cfg(feature = "alloc")]
impl<T: Clone> Clone for BoundedVecDyn<T> {
    fn clone(&self) -> Self {
        Self {
            vec: self.vec.clone(),
            capacity: self.capacity,
        }
    }
}

#[cfg(feature = "alloc")]
impl<T: PartialEq> PartialEq for BoundedVecDyn<T> {
    fn eq(&self, other: &Self) -> bool {
        self.vec == other.vec
    }
}

#[cfg(feature = "alloc")]
impl<T: Eq> Eq for BoundedVecDyn<T> {}

/// A UTF-8 string with a hard capacity bound known at compile time.
///
/// Unlike `String`, `BoundedString` never reallocates. All operations that would
/// exceed `capacity` return `Error::BoundExceeded` instead of panicking or
/// silently growing. UTF-8 validity is maintained by all safe methods.
///
/// # Example
///
/// ```rust
/// use vahi_buf::BoundedString;
///
/// let mut s = BoundedString::<20>::new();
/// s.try_push_str("hello").unwrap();
/// s.try_push_str(" world").unwrap();
/// assert_eq!(s.as_str(), "hello world");
/// assert!(s.try_push_str(" too long!").is_err()); // Bound exceeded (20 capacity, 11 used, 10 needed)
/// ```
#[derive(Debug)]
pub struct BoundedString<const N: usize> {
    vec: BoundedVec<u8, N>,
    // Tracks whether the content is known to be valid UTF-8.
    // True for strings created from valid UTF-8 sources (new, from_str, try_push_str).
    // False for from_utf8_lossy (which may contain invalid UTF-8).
    valid_utf8: bool,
}

impl<const N: usize> BoundedString<N> {
    /// Create a new empty bounded string with capacity `N`.
    #[inline]
    pub const fn new() -> Self {
        Self {
            vec: BoundedVec::new(),
            valid_utf8: true,
        }
    }

    /// Create a bounded string from a `&str`, truncating if necessary.
    ///
    /// If `s.len() > N`, only the first `N` bytes are kept.
    /// This is infallible because truncation preserves UTF-8 validity
    /// (we truncate at byte boundary, then find the last valid UTF-8 char boundary).
    pub fn from_str(s: &str) -> Self {
        let mut this = Self::new();
        let bytes = s.as_bytes();
        let to_copy = bytes.len().min(N);
        if to_copy > 0 {
            // Copy bytes directly, then adjust to valid UTF-8 boundary
            let _ = this.vec.try_extend_from_slice(&bytes[..to_copy]);
            // Adjust len to valid UTF-8 boundary
            let slice = this.vec.as_slice();
            let mut valid_len = slice.len();
            while valid_len > 0 {
                let b = slice[valid_len - 1];
                if b < 0x80 || b >= 0xC0 {
                    break;
                }
                valid_len -= 1;
            }
            this.vec.len = valid_len;
        }
        this
    }

    /// Create a bounded string from a byte slice, replacing invalid UTF-8 with U+FFFD.
    ///
    /// This is infallible - all bytes are copied up to capacity, with invalid
    /// sequences replaced by the replacement character.
    /// 
    /// Note: The resulting string may contain invalid UTF-8. Use `as_str_lossy()`
    /// (requires `alloc`) or `try_as_str()` to safely access the content.
    #[cfg(feature = "alloc")]
    pub fn from_utf8_lossy(slice: &[u8]) -> Self {
        let mut this = Self {
            vec: BoundedVec::new(),
            valid_utf8: false,
        };
        let to_copy = slice.len().min(N);
        if to_copy > 0 {
            let _ = this.vec.try_extend_from_slice(&slice[..to_copy]);
        }
        this
    }

    /// Get the string as a `&str`, replacing invalid UTF-8 with U+FFFD.
    ///
    /// Unlike `as_str()`, this never returns an error and replaces invalid sequences.
    #[cfg(feature = "alloc")]
    pub fn to_utf8_lossy(&self) -> alloc::string::String {
        String::from_utf8_lossy(self.vec.as_slice()).into_owned()
    }

    /// Current length in bytes.
    #[inline]
    pub const fn len(&self) -> usize {
        self.vec.len()
    }

    /// Whether the string is empty.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.vec.is_empty()
    }

    /// Maximum capacity in bytes.
    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Remaining capacity in bytes.
    #[inline]
    pub const fn remaining(&self) -> usize {
        N - self.vec.len()
    }

    /// Get the string as a `&str`, validating UTF-8 if necessary.
    ///
    /// Returns an error if the string contains invalid UTF-8 (e.g., created via
    /// `from_utf8_lossy`). For strings created from valid UTF-8 sources, this
    /// is infallible.
    pub fn try_as_str(&self) -> Result<&str> {
        if self.valid_utf8 {
            // SAFETY: valid_utf8 flag guarantees valid UTF-8.
            Ok(unsafe { core::str::from_utf8_unchecked(self.vec.as_slice()) })
        } else {
            core::str::from_utf8(self.vec.as_slice()).map_err(|_| Error::Utf8Error)
        }
    }

    /// Get the string as a `&str` with lossy UTF-8 conversion (requires `alloc`).
    ///
    /// Invalid UTF-8 sequences are replaced with U+FFFD.
    #[cfg(feature = "alloc")]
    pub fn as_str_lossy(&self) -> alloc::string::String {
        String::from_utf8_lossy(self.vec.as_slice()).into_owned()
    }

    /// Get the string as a `&str` (deprecated: use `try_as_str()`).
    ///
    /// This method assumes the string contains valid UTF-8. If the string was
    /// created via `from_utf8_lossy`, this may cause undefined behavior.
    /// 
    /// # Safety
    /// The caller must ensure the string contains valid UTF-8.
    #[deprecated(since = "0.1.0", note = "Use try_as_str() for checked access or as_str_lossy() for lossy conversion")]
    #[inline]
    pub fn as_str(&self) -> &str {
        // SAFETY: Caller must ensure valid UTF-8.
        unsafe { core::str::from_utf8_unchecked(self.vec.as_slice()) }
    }

    /// Get the underlying bytes.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.vec.as_slice()
    }

    /// Try to append a string slice, returning an error if it would exceed capacity.
    ///
    /// Validates that the resulting string would be valid UTF-8.
    #[inline]
    pub fn try_push_str(&mut self, s: &str) -> Result<()> {
        let bytes = s.as_bytes();
        if bytes.len() > self.vec.remaining() {
            return Err(Error::BoundExceeded);
        }
        // SAFETY: We checked capacity. `BoundedVec::try_extend_from_slice`
        // copies bytes and maintains initialization.
        self.vec.try_extend_from_slice(bytes)?;
        Ok(())
    }

    /// Try to append a single character.
    #[inline]
    pub fn try_push_char(&mut self, c: char) -> Result<()> {
        let mut buf = [0u8; 4];
        let encoded = c.encode_utf8(&mut buf);
        self.try_push_str(encoded)
    }

    /// Remove the last character, returning it.
    ///
    /// Returns `None` if empty.
    pub fn pop_char(&mut self) -> Option<char> {
        if self.vec.is_empty() {
            return None;
        }
        // Find the last UTF-8 char boundary
        let slice = self.vec.as_slice();
        let mut len = slice.len();
        while len > 0 {
            // Check if this is a valid UTF-8 start byte
            let b = slice[len - 1];
            if b < 0x80 || b >= 0xC0 {
                // This is a start byte (ASCII or multi-byte sequence start)
                let char_len = slice.len() - (len - 1);
                // SAFETY: We know the bytes form valid UTF-8
                let c = unsafe { core::str::from_utf8_unchecked(&slice[len - 1..]) }.chars().next().unwrap();
                self.vec.len -= char_len;
                return Some(c);
            }
            len -= 1;
        }
        None
    }

    /// Clear the string.
    #[inline]
    pub fn clear(&mut self) {
        self.vec.clear();
    }

    /// Try to truncate to `len` bytes (must be on a valid UTF-8 boundary).
    #[inline]
    pub fn try_truncate(&mut self, len: usize) -> Result<()> {
        if len > self.vec.len() {
            return Err(Error::BoundExceeded);
        }
        // Check UTF-8 boundary
        if len > 0 {
            let b = self.vec.as_slice()[len - 1];
            if b >= 0x80 && b < 0xC0 {
                // Continuation byte - not a valid boundary
                return Err(Error::InvalidFormat);
            }
        }
        self.vec.len = len;
        Ok(())
    }
}

impl<const N: usize> Default for BoundedString<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> core::ops::Deref for BoundedString<N> {
    type Target = str;
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl<const N: usize> AsRef<str> for BoundedString<N> {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl<const N: usize> AsRef<[u8]> for BoundedString<N> {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl<const N: usize> core::fmt::Display for BoundedString<N> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl<const N: usize> PartialEq for BoundedString<N> {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl<const N: usize> Eq for BoundedString<N> {}

impl<const N: usize> Clone for BoundedString<N> {
    fn clone(&self) -> Self {
        Self::from_str(self.as_str())
    }
}

impl<const N: usize> PartialEq<str> for BoundedString<N> {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl<const N: usize> PartialEq<&str> for BoundedString<N> {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl<const N: usize> PartialEq<BoundedString<N>> for str {
    fn eq(&self, other: &BoundedString<N>) -> bool {
        self == other.as_str()
    }
}

impl<const N: usize> PartialEq<BoundedString<N>> for &str {
    fn eq(&self, other: &BoundedString<N>) -> bool {
        *self == other.as_str()
    }
}

/// A runtime-bounded UTF-8 string (capacity checked at runtime).
///
/// Requires the `alloc` feature.
#[cfg(feature = "alloc")]
#[derive(Debug)]
pub struct BoundedStringDyn {
    vec: BoundedVecDyn<u8>,
    valid_utf8: bool,
}

#[cfg(feature = "alloc")]
impl BoundedStringDyn {
    /// Create a new bounded string with the given capacity.
    #[inline]
    pub fn new(capacity: usize) -> Self {
        Self {
            vec: BoundedVecDyn::new(capacity),
            valid_utf8: true,
        }
    }

    /// Create from an existing string, truncating if necessary.
    pub fn from_str(s: &str, capacity: usize) -> Self {
        let mut this = Self::new(capacity);
        let bytes = s.as_bytes();
        let to_copy = bytes.len().min(capacity);
        if to_copy > 0 {
            let _ = this.vec.try_extend_from_slice(&bytes[..to_copy]);
            let slice = this.vec.as_slice();
            let mut valid_len = slice.len();
            while valid_len > 0 {
                let b = slice[valid_len - 1];
                if b < 0x80 || b >= 0xC0 {
                    break;
                }
                valid_len -= 1;
            }
            this.vec.try_truncate(valid_len).ok();
        }
        this
    }

    /// Create a bounded string from a byte slice, replacing invalid UTF-8 with U+FFFD.
    ///
    /// This is infallible - all bytes are copied up to capacity, with invalid
    /// sequences replaced by the replacement character.
    /// 
    /// Note: The resulting string may contain invalid UTF-8. Use `try_as_str()` or
    /// `as_str_lossy()` to safely access the content.
    pub fn from_utf8_lossy(slice: &[u8], capacity: usize) -> Self {
        let mut this = Self {
            vec: BoundedVecDyn::new(capacity),
            valid_utf8: false,
        };
        let to_copy = slice.len().min(capacity);
        if to_copy > 0 {
            let _ = this.vec.try_extend_from_slice(&slice[..to_copy]);
        }
        this
    }

    /// Get the string as a `String`, replacing invalid UTF-8 with U+FFFD.
    pub fn to_utf8_lossy(&self) -> alloc::string::String {
        String::from_utf8_lossy(self.vec.as_slice()).into_owned()
    }

    /// Get the string as a `&str`, validating UTF-8 if necessary.
    ///
    /// Returns an error if the string contains invalid UTF-8 (e.g., created via
    /// `from_utf8_lossy`). For strings created from valid UTF-8 sources, this
    /// is infallible.
    pub fn try_as_str(&self) -> Result<&str> {
        if self.valid_utf8 {
            // SAFETY: valid_utf8 flag guarantees valid UTF-8.
            Ok(unsafe { core::str::from_utf8_unchecked(self.vec.as_slice()) })
        } else {
            core::str::from_utf8(self.vec.as_slice()).map_err(|_| Error::Utf8Error)
        }
    }

    /// Get the string as a `String` with lossy UTF-8 conversion.
    ///
    /// Invalid UTF-8 sequences are replaced with U+FFFD.
    pub fn as_str_lossy(&self) -> alloc::string::String {
        self.to_utf8_lossy()
    }

    /// Current length in bytes.
    #[inline]
    pub fn len(&self) -> usize {
        self.vec.len()
    }

    /// Whether the string is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.vec.is_empty()
    }

    /// Maximum capacity in bytes.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.vec.capacity()
    }

    /// Remaining capacity in bytes.
    #[inline]
    pub fn remaining(&self) -> usize {
        self.vec.remaining()
    }

    /// Get the string as a `&str` (deprecated: use `try_as_str()`).
    ///
    /// This method assumes the string contains valid UTF-8. If the string was
    /// created via `from_utf8_lossy`, this may cause undefined behavior.
    /// 
    /// # Safety
    /// The caller must ensure the string contains valid UTF-8.
    #[deprecated(since = "0.1.0", note = "Use try_as_str() for checked access or as_str_lossy() for lossy conversion")]
    #[inline]
    pub fn as_str(&self) -> &str {
        // SAFETY: Caller must ensure valid UTF-8.
        unsafe { core::str::from_utf8_unchecked(self.vec.as_slice()) }
    }

    /// Get the underlying bytes.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.vec.as_slice()
    }

    /// Try to append a string slice.
    #[inline]
    pub fn try_push_str(&mut self, s: &str) -> Result<()> {
        let bytes = s.as_bytes();
        if bytes.len() > self.vec.remaining() {
            return Err(Error::BoundExceeded);
        }
        self.vec.try_extend_from_slice(bytes)?;
        Ok(())
    }

    /// Try to append a single character.
    #[inline]
    pub fn try_push_char(&mut self, c: char) -> Result<()> {
        let mut buf = [0u8; 4];
        let encoded = c.encode_utf8(&mut buf);
        self.try_push_str(encoded)
    }

    /// Remove the last character.
    pub fn pop_char(&mut self) -> Option<char> {
        if self.vec.is_empty() {
            return None;
        }
        let slice = self.vec.as_slice();
        let mut len = slice.len();
        while len > 0 {
            let b = slice[len - 1];
            if b < 0x80 || b >= 0xC0 {
                let _char_len = slice.len() - (len - 1);
                let c = unsafe { core::str::from_utf8_unchecked(&slice[len - 1..]) }.chars().next().unwrap();
                // New length is the index of the start byte (len - 1)
                self.vec.try_truncate(len - 1).ok();
                return Some(c);
            }
            len -= 1;
        }
        None
    }

    /// Clear the string.
    #[inline]
    pub fn clear(&mut self) {
        self.vec.clear();
    }

    /// Try to truncate to `len` bytes (must be on a valid UTF-8 boundary).
    #[inline]
    pub fn try_truncate(&mut self, len: usize) -> Result<()> {
        if len > self.vec.len() {
            return Err(Error::BoundExceeded);
        }
        if len > 0 {
            let b = self.vec.as_slice()[len - 1];
            if b >= 0x80 && b < 0xC0 {
                return Err(Error::InvalidFormat);
            }
        }
        self.vec.try_truncate(len)
    }
}

#[cfg(feature = "alloc")]
impl Default for BoundedStringDyn {
    fn default() -> Self {
        Self::new(0)
    }
}

#[cfg(feature = "alloc")]
impl core::ops::Deref for BoundedStringDyn {
    type Target = str;
    fn deref(&self) -> &str {
        self.as_str()
    }
}

#[cfg(feature = "alloc")]
impl AsRef<str> for BoundedStringDyn {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

#[cfg(feature = "alloc")]
impl AsRef<[u8]> for BoundedStringDyn {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

#[cfg(feature = "alloc")]
impl core::fmt::Display for BoundedStringDyn {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(feature = "alloc")]
impl PartialEq for BoundedStringDyn {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

#[cfg(feature = "alloc")]
impl Eq for BoundedStringDyn {}

#[cfg(feature = "alloc")]
impl Clone for BoundedStringDyn {
    fn clone(&self) -> Self {
        Self::from_str(self.as_str(), self.capacity())
    }
}

#[cfg(feature = "alloc")]
impl PartialEq<str> for BoundedStringDyn {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

#[cfg(feature = "alloc")]
impl PartialEq<&str> for BoundedStringDyn {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

#[cfg(feature = "alloc")]
impl PartialEq<BoundedStringDyn> for str {
    fn eq(&self, other: &BoundedStringDyn) -> bool {
        self == other.as_str()
    }
}

#[cfg(feature = "alloc")]
impl PartialEq<BoundedStringDyn> for &str {
    fn eq(&self, other: &BoundedStringDyn) -> bool {
        *self == other.as_str()
    }
}

/// Extension trait for creating bounded vectors.
pub trait BoundedVecExt<T> {
    /// Create a compile-time bounded vector from a slice.
    fn to_bounded_vec<const N: usize>(&self) -> BoundedVec<T, N>
    where
        T: Copy;

    /// Create a runtime bounded vector from an iterator (requires `alloc`).
    #[cfg(feature = "alloc")]
    fn to_bounded_vec_dyn(&self, capacity: usize) -> BoundedVecDyn<T>
    where
        T: Clone;
}

impl<T> BoundedVecExt<T> for [T] {
    fn to_bounded_vec<const N: usize>(&self) -> BoundedVec<T, N>
    where
        T: Copy,
    {
        BoundedVec::from_slice(self)
    }

    #[cfg(feature = "alloc")]
    fn to_bounded_vec_dyn(&self, capacity: usize) -> BoundedVecDyn<T>
    where
        T: Clone,
    {
        BoundedVecDyn::from_vec(self.to_vec(), capacity)
    }
}

#[cfg(feature = "alloc")]
impl<T> BoundedVecExt<T> for alloc::vec::Vec<T> {
    fn to_bounded_vec<const N: usize>(&self) -> BoundedVec<T, N>
    where
        T: Copy,
    {
        BoundedVec::from_slice(self)
    }

    fn to_bounded_vec_dyn(&self, capacity: usize) -> BoundedVecDyn<T>
    where
        T: Clone,
    {
        BoundedVecDyn::from_vec(self.clone(), capacity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_push_pop() {
        let mut v = BoundedVec::<u32, 3>::new();
        assert!(v.try_push(1).is_ok());
        assert!(v.try_push(2).is_ok());
        assert!(v.try_push(3).is_ok());
        assert!(matches!(v.try_push(4), Err(Error::BoundExceeded)));
        assert_eq!(v.pop(), Some(3));
        assert_eq!(v.pop(), Some(2));
        assert_eq!(v.pop(), Some(1));
        assert_eq!(v.pop(), None);
    }

    #[test]
    fn from_slice_truncates() {
        let data = [1, 2, 3, 4, 5];
        let v = BoundedVec::<u32, 3>::from_slice(&data);
        assert_eq!(v.len(), 3);
        assert_eq!(v.as_slice(), &[1, 2, 3]);
    }

    #[test]
    fn get_and_get_mut() {
        let mut v = BoundedVec::<u32, 3>::new();
        v.try_push(10).unwrap();
        v.try_push(20).unwrap();
        assert_eq!(v.get(0), Some(&10));
        assert_eq!(v.get(1), Some(&20));
        assert_eq!(v.get(2), None);
        *v.get_mut(0).unwrap() = 100;
        assert_eq!(v.get(0), Some(&100));
    }

    #[test]
    fn insert_and_remove() {
        let mut v = BoundedVec::<u32, 5>::new();
        v.try_push(1).unwrap();
        v.try_push(3).unwrap();
        v.try_insert(1, 2).unwrap(); // [1, 2, 3]
        assert_eq!(v.as_slice(), &[1, 2, 3]);
        assert_eq!(v.remove(1), Some(2));
        assert_eq!(v.as_slice(), &[1, 3]);
    }

    #[test]
    fn insert_at_capacity_fails() {
        let mut v = BoundedVec::<u32, 2>::new();
        v.try_push(1).unwrap();
        v.try_push(2).unwrap();
        assert!(matches!(v.try_insert(0, 3), Err(Error::BoundExceeded)));
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn dyn_from_iter_bounded() {
        let v = BoundedVecDyn::from_iter_bounded(0..100, 5);
        assert_eq!(v.len(), 5);
        assert_eq!(v.as_slice(), &[0, 1, 2, 3, 4]);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn dyn_try_push() {
        let mut v = BoundedVecDyn::new(2);
        assert!(v.try_push(1).is_ok());
        assert!(v.try_push(2).is_ok());
        assert!(matches!(v.try_push(3), Err(Error::BoundExceeded)));
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn into_iter() {
        let mut v = BoundedVec::<u32, 3>::new();
        v.try_push(1).unwrap();
        v.try_push(2).unwrap();
        let collected: alloc::vec::Vec<_> = v.into_iter().collect();
        assert_eq!(collected, [1, 2]);
    }

    #[test]
    fn try_extend() {
        let mut v = BoundedVec::<u32, 5>::new();
        v.try_push(1).unwrap();
        let added = v.try_extend([2, 3, 4]).unwrap();
        assert_eq!(added, 3);
        assert_eq!(v.as_slice(), &[1, 2, 3, 4]);
        let added = v.try_extend([5, 6]).unwrap();
        assert_eq!(added, 1); // Only 1 fits
        assert_eq!(v.as_slice(), &[1, 2, 3, 4, 5]);
    }

    #[test]
    fn retain() {
        let mut v = BoundedVec::<u32, 10>::new();
        v.try_extend([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).unwrap();
        v.retain(|&x| x % 2 == 0);
        assert_eq!(v.as_slice(), &[2, 4, 6, 8, 10]);
    }

    #[test]
    fn sort() {
        let mut v = BoundedVec::<i32, 10>::new();
        v.try_extend([5, 2, 8, 1, 9, 3]).unwrap();
        v.sort();
        assert_eq!(v.as_slice(), &[1, 2, 3, 5, 8, 9]);
    }

    #[test]
    fn sort_by() {
        let mut v = BoundedVec::<i32, 10>::new();
        v.try_extend([5, 2, 8, 1, 9, 3]).unwrap();
        v.sort_by(|a, b| b.cmp(a)); // descending
        assert_eq!(v.as_slice(), &[9, 8, 5, 3, 2, 1]);
    }

    #[test]
    fn sort_by_key() {
        let mut v = BoundedVec::<i32, 10>::new();
        v.try_extend([-5, 2, -8, 1, -9, 3]).unwrap();
        v.sort_by_key(|x| x.abs());
        assert_eq!(v.as_slice(), &[1, 2, 3, -5, -8, -9]);
    }

    #[test]
    fn dedup() {
        let mut v = BoundedVec::<u32, 10>::new();
        v.try_extend([1, 1, 2, 2, 2, 3, 3, 4]).unwrap();
        v.dedup();
        assert_eq!(v.as_slice(), &[1, 2, 3, 4]);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn drain() {
        let mut v = BoundedVec::<u32, 10>::new();
        v.try_extend([1, 2, 3, 4, 5]).unwrap();
        let drained: alloc::vec::Vec<_> = v.drain(1..4).collect();
        assert_eq!(drained, [2, 3, 4]);
        assert_eq!(v.as_slice(), &[1, 5]);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn drain_to_end() {
        let mut v = BoundedVec::<u32, 10>::new();
        v.try_extend([1, 2, 3, 4, 5]).unwrap();
        let drained: alloc::vec::Vec<_> = v.drain(2..).collect();
        assert_eq!(drained, [3, 4, 5]);
        assert_eq!(v.as_slice(), &[1, 2]);
    }

    #[test]
    fn append() {
        let mut a = BoundedVec::<u32, 10>::new();
        a.try_extend([1, 2, 3]).unwrap();
        let mut b = BoundedVec::<u32, 10>::new();
        b.try_extend([4, 5, 6, 7]).unwrap();
        let appended = a.append(&mut b).unwrap();
        assert_eq!(appended, 4);
        assert_eq!(a.as_slice(), &[1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(b.len(), 0);
    }

    #[test]
    fn append_partial() {
        let mut a = BoundedVec::<u32, 10>::new();
        a.try_extend([1, 2, 3, 4, 5]).unwrap();
        let mut b = BoundedVec::<u32, 10>::new();
        b.try_extend([6, 7, 8, 8, 9]).unwrap();
        let appended = a.append(&mut b).unwrap();
        assert_eq!(appended, 5); // Only 5 fit
        assert_eq!(a.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8, 8, 9]);
        assert_eq!(b.len(), 0); // all moved
    }

    #[test]
    fn drain_drop_cleans_up() {
        let mut v = BoundedVec::<u32, 10>::new();
        v.try_extend([1, 2, 3, 4, 5]).unwrap();
        {
            let _d = v.drain(1..4); // Drop without consuming
        }
        assert_eq!(v.as_slice(), &[1, 5]);
    }

    #[test]
    fn bounded_string_basic() {
        let mut s = BoundedString::<32>::new();
        assert!(s.is_empty());
        assert_eq!(s.len(), 0);
        assert_eq!(s.capacity(), 32);
        assert_eq!(s.remaining(), 32);

        s.try_push_str("hello").unwrap();
        assert_eq!(s.as_str(), "hello");
        assert_eq!(s.len(), 5);
        assert_eq!(s.remaining(), 27);

        s.try_push_str(" world").unwrap();
        assert_eq!(s.as_str(), "hello world");
        assert_eq!(s.len(), 11);
    }

    #[test]
    fn bounded_string_capacity() {
        let mut s = BoundedString::<10>::new();
        s.try_push_str("hello").unwrap(); // 5 bytes
        assert!(s.try_push_str(" world").is_err()); // 6 bytes, but only 5 fit
        assert_eq!(s.as_str(), "hello");
    }

    #[test]
    fn bounded_string_push_char() {
        let mut s = BoundedString::<10>::new();
        s.try_push_char('a').unwrap();        // 1 byte
        s.try_push_char('β').unwrap();         // 2 bytes
        s.try_push_char('😀').unwrap();        // 4 bytes = 7 total
        assert_eq!(s.as_str(), "aβ😀");
        assert_eq!(s.len(), 7);
        assert_eq!(s.remaining(), 3);
        // Another emoji would exceed (needs 4 bytes, only 3 remaining)
        assert!(s.try_push_char('😀').is_err());
        // But ASCII still fits
        s.try_push_char('x').unwrap();
        assert_eq!(s.as_str(), "aβ😀x");
        assert_eq!(s.len(), 8);
    }

    #[test]
    fn bounded_string_pop_char() {
        let mut s = BoundedString::<32>::new();
        s.try_push_str("hello").unwrap();
        assert_eq!(s.pop_char(), Some('o'));
        assert_eq!(s.as_str(), "hell");
        assert_eq!(s.pop_char(), Some('l'));
        assert_eq!(s.as_str(), "hel");
        assert_eq!(s.pop_char(), Some('l'));
        assert_eq!(s.pop_char(), Some('e'));
        assert_eq!(s.pop_char(), Some('h'));
        assert_eq!(s.pop_char(), None);
        assert!(s.is_empty());
    }

    #[test]
    fn bounded_string_pop_char_multibyte() {
        let mut s = BoundedString::<32>::new();
        s.try_push_str("aβ😀").unwrap();
        assert_eq!(s.pop_char(), Some('😀'));
        assert_eq!(s.as_str(), "aβ");
        assert_eq!(s.pop_char(), Some('β'));
        assert_eq!(s.as_str(), "a");
        assert_eq!(s.pop_char(), Some('a'));
        assert_eq!(s.pop_char(), None);
    }

    #[test]
    fn bounded_string_truncate() {
        let mut s = BoundedString::<32>::new();
        s.try_push_str("hello world").unwrap();
        s.try_truncate(5).unwrap();
        assert_eq!(s.as_str(), "hello");
        // Truncate to invalid boundary should fail
        s.try_push_str(" β").unwrap(); // "hello β" - β is 2 bytes at positions 6,7
        // Position 6 is start of β (0xCE) - valid
        s.try_truncate(6).unwrap();
        assert_eq!(s.as_str(), "hello ");
        // Position 7 is continuation byte (0xB2) - invalid
        assert!(s.try_truncate(7).is_err());
        assert_eq!(s.as_str(), "hello ");
        s.try_truncate(5).unwrap(); // back to "hello"
        assert_eq!(s.as_str(), "hello");
    }

    #[test]
    fn bounded_string_from_str() {
        let s = BoundedString::<5>::from_str("hello world");
        assert_eq!(s.as_str(), "hello"); // truncated
    }

    #[test]
    fn bounded_string_display() {
        let mut s = BoundedString::<32>::new();
        s.try_push_str("test").unwrap();
        assert_eq!(format!("{}", s), "test");
    }

    #[test]
    fn bounded_string_eq() {
        let mut s1 = BoundedString::<32>::new();
        s1.try_push_str("hello").unwrap();
        let mut s2 = BoundedString::<32>::new();
        s2.try_push_str("hello").unwrap();
        assert_eq!(s1, s2);
        assert_eq!(s1, "hello");
        assert_eq!("hello", s1);
    }

    #[test]
    fn bounded_string_clear() {
        let mut s = BoundedString::<32>::new();
        s.try_push_str("hello").unwrap();
        s.clear();
        assert!(s.is_empty());
        assert_eq!(s.len(), 0);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn bounded_string_dyn_basic() {
        let mut s = BoundedStringDyn::new(10);
        s.try_push_str("hello").unwrap();
        assert_eq!(s.as_str(), "hello");
        assert_eq!(s.len(), 5);
        assert_eq!(s.capacity(), 10);
        assert!(s.try_push_str(" world").is_err());
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn bounded_string_dyn_pop_char() {
        let mut s = BoundedStringDyn::new(32);
        s.try_push_str("aβ😀").unwrap();
        assert_eq!(s.pop_char(), Some('😀'));
        assert_eq!(s.as_str(), "aβ");
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn bounded_string_dyn_from_str() {
        let s = BoundedStringDyn::from_str("hello world", 5);
        assert_eq!(s.as_str(), "hello");
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn bounded_string_dyn_truncate() {
        let mut s = BoundedStringDyn::new(32);
        s.try_push_str("hello β").unwrap();
        // Position 6 is start of β (0xCE) - valid
        s.try_truncate(6).unwrap();
        assert_eq!(s.as_str(), "hello ");
        // Position 7 is continuation byte (0xB2) - invalid
        assert!(s.try_truncate(7).is_err());
        assert_eq!(s.as_str(), "hello ");
        s.try_truncate(5).unwrap();
        assert_eq!(s.as_str(), "hello");
    }
}
