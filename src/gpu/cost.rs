// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! GPU cost model for complete resident graph decodes, with explicit calibration.
//!
//! Fit against complete CUDA event measurements on the intended device and build.
//! Excludes setup, transfers, model learning and synchronized API latency.
//!
//! This is the device counterpart of [`crate::cost`], and deliberately not the same shape. The
//! CPU model ships fitted rates per SIMD target and prices a tree from a histogram, before
//! anything is encoded. A device decode depends on the dispatch chosen for a whole column, so
//! this model has no built-in rates: the caller supplies [`Coefficients`] fitted on its own
//! device, and [`Work`] is counted from a planned stream. This module only holds the two
//! vectors and their dot product; `pivco-cuda` fills in [`Work`], partly from the plan and
//! partly from the launches its device code selects.

use crate::Result;
use crate::error::pivco_ensure;

/// Nonnegative nanoseconds per unit of measured work, in the same order as [`Work`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Coefficients {
    pub launches: f64,
    pub read_bytes: f64,
    pub write_bytes: f64,
    pub scan_values: f64,
    pub lookup_values: f64,
    pub entropy_bytes: f64,
    pub copy_values: f64,
    pub vertical_values: f64,
    pub merge_values: f64,
    pub third_level_values: f64,
    pub deeper_values: f64,
}

/// Work predictors for a complete decode, counting logical reads and writes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Work {
    /// Submitted device operations, including the status reset.
    pub launches: u64,
    /// Body, alphabet and rank bytes read.
    pub read_bytes: u64,
    /// Output, reset and rank bytes written.
    pub write_bytes: u64,
    /// Values in materialized global rank buffers, rounded up to 32 per node.
    pub scan_values: u64,
    /// Values requiring a flat symbol lookup.
    pub lookup_values: u64,
    /// Decoded rANS bitmap bytes.
    pub entropy_bytes: u64,
    /// Values in uncompressed bypass blocks.
    pub copy_values: u64,
    /// Lookups in vertically packed nodes, including partial tiles.
    pub vertical_values: u64,
    /// Values routed at nonterminal bitmap splits.
    pub merge_values: u64,
    /// Bitmap visits after at least two earlier splits.
    pub third_level_values: u64,
    /// Additional penalty for bitmap visits after at least three earlier splits.
    pub deeper_values: u64,
}

/// A calibration for one GPU/build and the resident graph execution boundary.
#[derive(Clone, Copy, Debug)]
pub struct Model {
    coefficients: Coefficients,
}

impl Model {
    /// Construct a model from an explicit calibration.
    ///
    /// # Errors
    /// Rejects negative, non-finite and all-zero coefficient sets.
    pub fn new(coefficients: Coefficients) -> Result<Self> {
        let c = coefficients;
        let values = [
            c.launches,
            c.read_bytes,
            c.write_bytes,
            c.scan_values,
            c.lookup_values,
            c.entropy_bytes,
            c.copy_values,
            c.vertical_values,
            c.merge_values,
            c.third_level_values,
            c.deeper_values,
        ];
        pivco_ensure!(
            values.iter().all(|v| v.is_finite() && *v >= 0.0),
            "GPU coefficients must be finite and nonnegative"
        );
        pivco_ensure!(values.iter().any(|v| *v > 0.0), "GPU calibration is empty");
        Ok(Self { coefficients })
    }

    #[must_use]
    pub const fn coefficients(&self) -> Coefficients {
        self.coefficients
    }

    /// Estimated nanoseconds for the whole resident graph decode.
    #[must_use]
    pub fn decode_ns(&self, work: Work) -> f64 {
        let c = self.coefficients;
        c.launches * work.launches as f64
            + c.read_bytes * work.read_bytes as f64
            + c.write_bytes * work.write_bytes as f64
            + c.scan_values * work.scan_values as f64
            + c.lookup_values * work.lookup_values as f64
            + c.entropy_bytes * work.entropy_bytes as f64
            + c.copy_values * work.copy_values as f64
            + c.vertical_values * work.vertical_values as f64
            + c.merge_values * work.merge_values as f64
            + c.third_level_values * work.third_level_values as f64
            + c.deeper_values * work.deeper_values as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibration_uses_all_work_terms() {
        let model = Model::new(Coefficients {
            launches: 128.0,
            read_bytes: 1.0,
            write_bytes: 2.0,
            scan_values: 4.0,
            lookup_values: 8.0,
            entropy_bytes: 16.0,
            copy_values: 1.0,
            vertical_values: 2.0,
            merge_values: 3.0,
            third_level_values: 4.0,
            deeper_values: 5.0,
        })
        .expect("valid calibration");
        let work = Work {
            launches: 2,
            read_bytes: 4,
            write_bytes: 8,
            scan_values: 32,
            lookup_values: 16,
            entropy_bytes: 1,
            copy_values: 1,
            vertical_values: 2,
            merge_values: 3,
            third_level_values: 4,
            deeper_values: 5,
        };
        assert_eq!(model.decode_ns(work).to_bits(), 603_f64.to_bits());
    }
    #[test]
    fn calibration_rejects_invalid_coefficients() {
        for launches in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                Model::new(Coefficients {
                    launches,
                    ..Coefficients::default()
                })
                .is_err()
            );
        }
    }
}
