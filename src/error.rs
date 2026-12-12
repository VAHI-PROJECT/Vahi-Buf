//! Error types for bounded I/O operations.

use core::fmt;

/// Result type for bounded operations.
pub type Result<T> = core::result::Result<T, Error>;

/// Errors from bounded I/O operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The operation would exceed the declared bound.
    BoundExceeded,
    /// End of input reached before satisfying the read.
    UnexpectedEof,
    /// Invalid input format (e.g., malformed length prefix).
    InvalidFormat,
    /// Buffer too small for the requested operation.
    BufferTooSmall,
    /// Arithmetic overflow during bounds calculation.
    Overflow,
    /// The iterator's parser function returned an error.
    ParserError,
    /// Invalid UTF-8 sequence.
    Utf8Error,
    /// Checksum verification failed.
    ChecksumMismatch,
}

/// Position information for debugging errors.
///
/// Captures where in the input stream an error occurred.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErrorPos {
    /// Byte offset from the start of the input.
    pub offset: usize,
    /// The declared bound/limit at the time of the error.
    pub limit: usize,
    /// The kind of error that occurred.
    pub kind: Error,
}

impl ErrorPos {
    /// Create a new error position.
    #[inline]
    pub const fn new(offset: usize, limit: usize, kind: Error) -> Self {
        Self {
            offset,
            limit,
            kind,
        }
    }

    /// Remaining bytes at the point of error.
    #[inline]
    pub fn remaining(&self) -> usize {
        self.limit.saturating_sub(self.offset)
    }
}

impl fmt::Display for ErrorPos {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} at offset {} (limit {}, {} remaining)",
            self.kind,
            self.offset,
            self.limit,
            self.remaining()
        )
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Error::BoundExceeded => "operation exceeds declared bound",
            Error::UnexpectedEof => "unexpected end of input",
            Error::InvalidFormat => "invalid input format",
            Error::BufferTooSmall => "buffer too small",
            Error::Overflow => "arithmetic overflow in bounds calculation",
            Error::ParserError => "parser function returned error",
            Error::Utf8Error => "invalid UTF-8 sequence",
            Error::ChecksumMismatch => "checksum verification failed",
        };
        write!(f, "{}", msg)
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Error {}

/// Trait for converting parser errors into `Error::ParserError`.
///
/// Implement this for your parser's error type to use it with `BoundedIter`.
///
/// # Example
///
/// ```rust
/// use vahi_buf::{Error, IntoBoundedError};
///
/// #[derive(Debug)]
/// struct MyParseError;
///
/// impl IntoBoundedError for MyParseError {
///     fn into_bounded_error(self) -> Error {
///         Error::InvalidFormat
///     }
/// }
/// ```
pub trait IntoBoundedError {
    /// Convert into `Error::ParserError`.
    fn into_bounded_error(self) -> Error;
}

impl IntoBoundedError for Error {
    fn into_bounded_error(self) -> Error {
        self
    }
}

// Note: No blanket implementation is provided. Users should implement
// `IntoBoundedError` for their specific error types. This avoids trait
// conflicts and makes error conversion explicit.
