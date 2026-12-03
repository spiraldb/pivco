// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Error and result types for the `pivco` codec.

use alloc::string::String;
use core::fmt;

/// Error returned by PIVCO encoding, decoding, validation, or predicate evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    message: String,
}

impl Error {
    /// Creates a new codec error with a diagnostic message.
    #[inline]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Returns the error message.
    #[inline]
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Error {}

/// Result type for `pivco` operations.
pub type Result<T> = core::result::Result<T, Error>;

macro_rules! pivco_err {
    ($($arg:tt)*) => {
        $crate::Error::new(::alloc::format!($($arg)*))
    };
}

macro_rules! pivco_bail {
    ($($arg:tt)*) => {
        return ::core::result::Result::Err($crate::error::pivco_err!($($arg)*))
    };
}

macro_rules! pivco_ensure {
    ($cond:expr, $($arg:tt)*) => {
        if !($cond) {
            $crate::error::pivco_bail!($($arg)*);
        }
    };
}

macro_rules! pivco_ensure_eq {
    ($left:expr, $right:expr, $($arg:tt)*) => {
        if ($left) != ($right) {
            $crate::error::pivco_bail!($($arg)*);
        }
    };
}

pub(crate) use pivco_bail;
pub(crate) use pivco_ensure;
pub(crate) use pivco_ensure_eq;
pub(crate) use pivco_err;
