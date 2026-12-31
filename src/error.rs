// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Error and result types for the `pivco` codec.

use alloc::string::String;
use core::fmt;

/// Error returned by PIVCO encoding, decoding, validation, or predicate evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A fitted tree cannot represent this byte. The caller may fit another tree and retry.
    MissingSymbol { symbol: u8 },
    /// The encoded stream, tree or block failed validation.
    InvalidData(String),
    /// The requested range, index or encoder configuration is invalid.
    InvalidArgument(String),
    /// The destination has the wrong length.
    OutputLength { required: usize, actual: usize },
    /// A range predicate needs an ordered tree.
    UnorderedTree,
    /// A reader or writer cannot support this format version.
    UnsupportedVersion { version: u8 },
    /// The stream requires unknown features.
    UnsupportedFeatures { bits: u64 },
    /// A size or allocation limit was exceeded.
    LimitExceeded(String),
    /// A device or external backend reported a failure.
    Backend(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSymbol { symbol } => {
                write!(f, "Byte {symbol:#04x} is not present in PivcoTree")
            }
            Self::InvalidData(message)
            | Self::InvalidArgument(message)
            | Self::LimitExceeded(message)
            | Self::Backend(message) => f.write_str(message),
            Self::OutputLength { required, actual } => {
                write!(f, "Expected output length {required}, got {actual}")
            }
            Self::UnorderedTree => {
                f.write_str("Range predicate requires an OrderPreserving PivcoTree")
            }
            Self::UnsupportedVersion { version } => {
                write!(f, "Unsupported PIVCO format version {version}")
            }
            Self::UnsupportedFeatures { bits } => {
                write!(f, "Unsupported PIVCO format features {bits:#x}")
            }
        }
    }
}

impl core::error::Error for Error {}

/// Result type for `pivco` operations.
pub type Result<T> = core::result::Result<T, Error>;

macro_rules! pivco_err {
    ($($arg:tt)*) => {
        $crate::Error::InvalidData(::alloc::format!($($arg)*))
    };
}

macro_rules! pivco_bail {
    ($($arg:tt)*) => {
        return ::core::result::Result::Err($crate::error::pivco_err!($($arg)*))
    };
}

macro_rules! ensure_argument {
    ($cond:expr, $($arg:tt)*) => {
        if !($cond) {
            return ::core::result::Result::Err($crate::Error::InvalidArgument(::alloc::format!($($arg)*)));
        }
    };
}

pub(crate) use ensure_argument;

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
