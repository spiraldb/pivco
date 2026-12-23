// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! CUDA execution of existing Pivco byte streams.
#![cfg(feature = "cuda")]

use pivco::{
    BytesView, Error, Result,
    gpu::{DecodePlan, Node, Tile, rans_tables},
};
use std::{
    ffi::{CStr, c_char, c_void},
    marker::PhantomData,
    rc::Rc,
    sync::OnceLock,
};

unsafe extern "C" {
    fn pivco_cuda_create(
        ctx: *mut *mut c_void,
        nodes: *const Node,
        nnodes: usize,
        tiles: *const Tile,
        ntiles: usize,
        jobs: *const u32,
        njobs: usize,
        wire: *const u8,
        nwire: usize,
        symbols: *const u8,
        nsymbols: usize,
        tables: *const u32,
        words: usize,
        len: usize,
    ) -> i32;
    fn pivco_cuda_decode(ctx: *mut c_void, out: *mut u8, specialized: bool) -> i32;
    fn pivco_cuda_time_graph(
        ctx: *mut c_void,
        specialized: bool,
        repeats: u32,
        out: *mut u8,
        ms: *mut f32,
    ) -> i32;
    #[cfg(feature = "cost")]
    fn pivco_cuda_work(ctx: *const c_void, specialized: bool, work: *mut u64);
    fn pivco_cuda_destroy(ctx: *mut c_void);
    fn pivco_cuda_error(status: i32) -> *const c_char;
}

fn check(status: i32) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    // SAFETY: the C API returns a static NUL-terminated CUDA error string.
    let message = unsafe { CStr::from_ptr(pivco_cuda_error(status)) }.to_string_lossy();
    Err(Error::new(format!("CUDA: {message}")))
}

/// Device implementation to use when decoding.
#[derive(Clone, Copy, Debug)]
pub enum Kernel {
    /// General traversal for every tile.
    General,
    /// Adjacent positions traverse compact nodes together.
    Specialized,
}

/// Uploaded compressed stream with reusable device allocations and a private CUDA stream.
/// Construction validates framing; each decode validates bitmap contents on the device.
/// Kept on its creating thread because CUDA device selection is thread-local.
pub struct CudaDecoder {
    #[cfg(feature = "cost")]
    work: pivco::gpu::cost::Work,
    ctx: *mut c_void,
    len: usize,
    _thread: PhantomData<Rc<()>>,
}

impl CudaDecoder {
    /// Plans and uploads a borrowed encoded byte view, retaining no borrow of host data.
    pub fn new(view: BytesView<'_>) -> Result<Self> {
        let mut plan = DecodePlan::new(view)?;
        plan.tiles.append(&mut plan.shallow_tiles);
        static TABLES: OnceLock<Vec<u32>> = OnceLock::new();
        let tables = TABLES.get_or_init(rans_tables);
        let mut decoder = Self {
            #[cfg(feature = "cost")]
            work: pivco::gpu::cost::Work {
                read_bytes: plan.symbols.len() as u64
                    + (0..view.num_blocks())
                        .map(|b| view.block(b).body.len() as u64)
                        .sum::<u64>(),
                write_bytes: plan.len as u64 + 4,
                lookup_values: plan
                    .nodes
                    .iter()
                    .filter(|n| (2..=8).contains(&n.kind) || (130..=136).contains(&n.kind))
                    .map(|n| u64::from(n.n))
                    .sum(),
                entropy_bytes: plan
                    .nodes
                    .iter()
                    .filter(|n| (32..64).contains(&n.kind))
                    .map(|n| u64::from(n.n.div_ceil(8)))
                    .sum(),
                ..pivco::gpu::cost::Work::default()
            },
            ctx: std::ptr::null_mut(),
            len: plan.len,
            _thread: PhantomData,
        };
        // SAFETY: all arrays have the passed lengths and live until the synchronous upload
        // returns. C++ owns copied device data and returns a context even on partial failure.
        check(unsafe {
            pivco_cuda_create(
                &mut decoder.ctx,
                plan.nodes.as_ptr(),
                plan.nodes.len(),
                plan.tiles.as_ptr(),
                plan.tiles.len(),
                plan.bitmaps.as_ptr(),
                plan.bitmaps.len(),
                view.bodies().as_ptr(),
                view.bodies().len(),
                plan.symbols.as_ptr(),
                plan.symbols.len(),
                tables.as_ptr(),
                plan.words as usize,
                plan.len,
            )
        })?;
        Ok(decoder)
    }

    /// Decodes into host memory and synchronizes. Output is unspecified on corruption errors.
    pub fn decode_into(&mut self, out: &mut [u8], kernel: Kernel) -> Result<()> {
        if out.len() < self.len {
            return Err(Error::new("CUDA output buffer too short"));
        }
        // SAFETY: context is live and exclusively borrowed, and output covers the decoded size.
        check(unsafe {
            pivco_cuda_decode(
                self.ctx,
                out.as_mut_ptr(),
                matches!(kernel, Kernel::Specialized),
            )
        })
    }

    /// Times a CUDA graph containing `repeats` complete decodes, excluding capture and
    /// setup. Poisoning device output before timing and downloading the timed result
    /// afterwards lets the caller verify that the measured work produced the right bytes.
    /// Both poison and download are outside the events. Returns milliseconds per decode.
    pub fn time_device_graph(
        &mut self,
        kernel: Kernel,
        repeats: u32,
        out: &mut [u8],
    ) -> Result<f64> {
        if repeats == 0 || out.len() < self.len {
            return Err(Error::new(
                "CUDA graph timing needs repeats > 0 and a full output buffer",
            ));
        }
        let mut ms = 0.0;
        // SAFETY: context is live and exclusively borrowed; output covers the decoded size.
        check(unsafe {
            pivco_cuda_time_graph(
                self.ctx,
                matches!(kernel, Kernel::Specialized),
                repeats,
                out.as_mut_ptr(),
                &mut ms,
            )
        })?;
        Ok(f64::from(ms) / f64::from(repeats))
    }
    #[cfg(feature = "cost")]
    /// Work predictors for a complete decode with cached host framing. Launch counts
    /// follow the selected device dispatch, including the validation reset. Traffic
    /// counts the body, alphabets, output and each materialized bitmap/rank word once;
    /// it excludes descriptor loads, repeated traversal reads and shared-memory work.
    /// These are calibration predictors, not profiler counters or transfer costs.
    pub fn work(&self, kernel: Kernel) -> pivco::gpu::cost::Work {
        let mut counters = [0u64; 2];
        // SAFETY: the live immutable context is only inspected, and the output has two words.
        unsafe {
            pivco_cuda_work(
                self.ctx,
                matches!(kernel, Kernel::Specialized),
                counters.as_mut_ptr(),
            )
        };
        let rank_bytes = counters[1] * 8;
        pivco::gpu::cost::Work {
            launches: counters[0],
            read_bytes: self.work.read_bytes + rank_bytes,
            write_bytes: self.work.write_bytes + rank_bytes,
            scan_values: counters[1] * 32,
            ..self.work
        }
    }
}

impl Drop for CudaDecoder {
    fn drop(&mut self) {
        // SAFETY: context is uniquely owned, or null after a failed allocation.
        unsafe { pivco_cuda_destroy(self.ctx) };
    }
}
