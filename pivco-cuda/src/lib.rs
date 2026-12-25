// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Compare complete Pivco byte streams for GPU decoding.

#[cfg(feature = "candidates")]
pub use pivco::candidates;

#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
pub use cuda::*;

#[cfg(any(feature = "cost", feature = "selector"))]
mod profile;
#[cfg(feature = "selector")]
pub use profile::features;
#[cfg(feature = "selector")]
pub mod selector;
