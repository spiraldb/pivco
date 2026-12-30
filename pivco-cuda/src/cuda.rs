// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! CUDA execution of existing Pivco byte streams.
use alloc::{boxed::Box, format, rc::Rc, vec::Vec};
use core::{
    ffi::{CStr, c_char, c_void},
    marker::PhantomData,
};
use once_cell::race::OnceBox;
use pivco::{
    BytesView, Error, Result,
    gpu::{DecodePlan, Node, Tile, rans_tables},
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
    fn pivco_cuda_batch_create(
        graph: *mut *mut c_void,
        contexts: *const *mut c_void,
        count: usize,
        streams: usize,
    ) -> i32;
    fn pivco_cuda_batch_decode(
        graph: *mut c_void,
        outputs: *const *mut u8,
        repeats: u32,
        ms: *mut f32,
    ) -> i32;
    fn pivco_cuda_batch_destroy(graph: *mut c_void);
    fn pivco_cuda_destroy(ctx: *mut c_void);
    fn pivco_cuda_error(status: i32) -> *const c_char;
}

fn check(status: i32) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    // SAFETY: the C API returns a static NUL-terminated CUDA error string.
    let message = unsafe { CStr::from_ptr(pivco_cuda_error(status)) }.to_string_lossy();
    Err(Error::Backend(format!("CUDA: {message}")))
}

/// Device implementation to use when decoding.
#[derive(Clone, Copy, Debug)]
pub enum Kernel {
    /// General traversal for every tile.
    General,
    /// Select optimized bitmap and traversal kernels for the uploaded plan.
    Specialized,
}

/// Uploaded compressed stream with reusable device allocations and private CUDA streams.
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
        // Racing initializers produce identical tables. OnceBox drops the losing copies.
        static TABLES: OnceBox<Vec<u32>> = OnceBox::new();
        let tables = TABLES.get_or_init(|| Box::new(rans_tables()));
        let mut decoder = Self {
            #[cfg(feature = "cost")]
            work: crate::profile::logical_work(&plan, view),
            ctx: core::ptr::null_mut(),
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
            return Err(Error::OutputLength {
                required: self.len,
                actual: out.len(),
            });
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
            return Err(Error::InvalidArgument(
                "CUDA graph timing needs repeats > 0 and a full output buffer".into(),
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

/// Reusable graph for concurrent, independent byte decodes on one device.
/// Holds exclusive access to the decoders for the lifetime of the graph.
pub struct CudaBatch<'a> {
    graph: *mut c_void,
    columns: &'a mut [CudaDecoder],
}

impl<'a> CudaBatch<'a> {
    /// Capture specialized decodes in round-robin order across the requested
    /// column streams. Direct binary blocks may also use an internal stream.
    /// Start with four streams for large columns on GH200. Keep the
    /// same device current for all decoders, graph replays and destruction.
    pub fn new(columns: &'a mut [CudaDecoder], streams: usize) -> Result<Self> {
        if streams == 0 || streams > columns.len() {
            return Err(Error::InvalidArgument(
                "need between one and the column count CUDA streams".into(),
            ));
        }
        let contexts: Vec<_> = columns.iter().map(|c| c.ctx).collect();
        let mut graph = core::ptr::null_mut();
        // SAFETY: the graph copies the pointer array and borrows each distinct
        // live context. The exclusive Rust borrow outlives graph destruction.
        check(unsafe {
            pivco_cuda_batch_create(&mut graph, contexts.as_ptr(), contexts.len(), streams)
        })?;
        Ok(Self { graph, columns })
    }

    /// Materialize every column, synchronizing and checking each result.
    /// As with CudaDecoder, discard outputs on any error.
    pub fn decode_into(&mut self, outputs: &mut [&mut [u8]]) -> Result<()> {
        self.replay(outputs, 1, core::ptr::null_mut())
    }

    /// Return mean milliseconds per full batch. Timings include all forked
    /// work and the join, excluding setup, warmup, validation and readback.
    pub fn time_device_graph(&mut self, repeats: u32, outputs: &mut [&mut [u8]]) -> Result<f64> {
        let mut ms = 0.;
        self.replay(outputs, repeats, &mut ms)?;
        Ok(f64::from(ms) / f64::from(repeats))
    }

    fn replay(&mut self, outputs: &mut [&mut [u8]], repeats: u32, ms: *mut f32) -> Result<()> {
        if repeats == 0
            || outputs.len() != self.columns.len()
            || outputs
                .iter()
                .zip(self.columns.iter())
                .any(|(out, c)| out.len() < c.len)
        {
            return Err(Error::InvalidArgument(
                "need positive repeats and one full output per column".into(),
            ));
        }
        let pointers: Vec<_> = outputs.iter_mut().map(|out| out.as_mut_ptr()).collect();
        // SAFETY: the graph and contexts are exclusively borrowed. The output
        // slices are disjoint and cover every column until readback completes.
        // The timing pointer is null or refers to a live local in time_device_graph.
        check(unsafe { pivco_cuda_batch_decode(self.graph, pointers.as_ptr(), repeats, ms) })
    }
}

impl Drop for CudaBatch<'_> {
    fn drop(&mut self) {
        // SAFETY: graph creation succeeded, and the contexts are still live.
        unsafe { pivco_cuda_batch_destroy(self.graph) };
    }
}
