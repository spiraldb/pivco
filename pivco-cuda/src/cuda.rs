// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! CUDA execution of existing Pivco byte streams.
use alloc::{boxed::Box, format, rc::Rc, vec::Vec};
use core::{
    ffi::{CStr, c_char, c_void},
    marker::PhantomData,
    mem::MaybeUninit,
};
use once_cell::race::OnceBox;
use pivco::{
    BytesView, Error, Result,
    gpu::{
        DecodePlan, Node, Tile,
        input::{DeviceLayout, MetadataSize, PlanBlock, Selection},
        rans_tables,
    },
};

#[repr(C)]
#[derive(Default)]
struct Metadata {
    blocks: *mut MaybeUninit<PlanBlock>,
    shapes: *mut MaybeUninit<Node>,
    symbols: *mut MaybeUninit<u8>,
}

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
    fn pivco_workspace_create(ctx: *mut *mut c_void, tables: *const u32) -> i32;
    fn pivco_workspace_destroy(ctx: *mut c_void);
    fn pivco_workspace_input(ctx: *mut c_void, len: usize, data: *mut *mut u8) -> i32;
    fn pivco_workspace_metadata(
        ctx: *mut c_void,
        capacity: MetadataSize,
        host: *mut Metadata,
    ) -> i32;
    fn pivco_workspace_reserve(
        ctx: *mut c_void,
        count: u32,
        nodes: u32,
        words: u32,
        len: usize,
    ) -> i32;
    fn pivco_workspace_submit(
        ctx: *mut c_void,
        count: u32,
        nodes: u32,
        tiles: u32,
        words: u32,
        root_only: bool,
    ) -> i32;
    fn pivco_workspace_ready(ctx: *mut c_void, ready: *mut bool) -> i32;
    fn pivco_workspace_finish(ctx: *mut c_void, wait: bool, output: *mut *const u8) -> i32;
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

fn tables() -> &'static [u32] {
    static TABLES: OnceBox<Vec<u32>> = OnceBox::new();
    TABLES.get_or_init(|| Box::new(rans_tables()))
}

/// Reusable GPU planner with mapped host input and output. Keep the same
/// CUDA device current for the lifetime of this workspace. The input,
/// output and device arena grow only when their capacities are exceeded.
pub struct CudaWorkspace {
    ctx: *mut c_void,
    wire: *mut u8,
    len: usize,
    layout: DeviceLayout,
    selection: Selection,
    metadata: Metadata,
    capacity: MetadataSize,
    blocks: u32,
    pending: bool,
    _thread: PhantomData<Rc<()>>,
}

impl CudaWorkspace {
    /// Create a private stream and upload the static entropy tables once.
    pub fn new() -> Result<Self> {
        let mut w = Self {
            ctx: core::ptr::null_mut(),
            wire: core::ptr::null_mut(),
            len: 0,
            layout: DeviceLayout::default(),
            selection: Selection::Missing,
            metadata: Metadata::default(),
            capacity: MetadataSize::default(),
            blocks: 0,
            pending: false,
            _thread: PhantomData,
        };
        // SAFETY: creation always publishes ownership before any fallible setup.
        check(unsafe { pivco_workspace_create(&mut w.ctx, tables().as_ptr()) })?;
        Ok(w)
    }

    fn ensure_idle(&self) -> Result<()> {
        if self.pending {
            return Err(Error::InvalidArgument(
                "Finish the pending CUDA decode first".into(),
            ));
        }
        Ok(())
    }

    /// Fill this slice directly from the data source. Contents are unspecified
    /// when reused. Taking the slice invalidates cached directory metadata.
    pub fn input_mut(&mut self, len: usize) -> Result<&mut [u8]> {
        self.ensure_idle()?;
        if len > u32::MAX as usize - 16 {
            return Err(Error::LimitExceeded("CUDA input too large".into()));
        }
        // SAFETY: no previous decode is in flight. The workspace owns an
        // initialized mapped allocation with a guard for vector loads.
        check(unsafe { pivco_workspace_input(self.ctx, len, &mut self.wire) })?;
        self.len = len;
        self.selection = Selection::WholeInput;
        // SAFETY: the exclusive borrow prevents replacing or reading this
        // allocation until the caller finishes writing.
        Ok(unsafe { core::slice::from_raw_parts_mut(self.wire, len) })
    }

    fn write_layout(&mut self, containers: &[core::ops::Range<usize>]) -> Result<MetadataSize> {
        // SAFETY: while idle the input is initialized and disjoint from
        // the three writable ranges of the pinned metadata allocation.
        let wire = unsafe { core::slice::from_raw_parts(self.wire, self.len) };
        if self.metadata.blocks.is_null() {
            return self
                .layout
                .parse_into(wire, containers, &mut [], &mut [], &mut []);
        }
        let m = &self.metadata;
        let cap = self.capacity;
        // SAFETY: pivco_workspace_metadata returned these aligned, disjoint
        // ranges for exactly cap elements each. No GPU readers are active.
        unsafe {
            self.layout.parse_into(
                wire,
                containers,
                core::slice::from_raw_parts_mut(m.blocks, cap.blocks),
                core::slice::from_raw_parts_mut(m.shapes, cap.shapes),
                core::slice::from_raw_parts_mut(m.symbols, cap.symbols),
            )
        }
    }

    /// Select complete serialized containers in output order. Gaps are allowed.
    /// If preparation fails, retry with valid ranges or supply new input
    /// before submitting. A failed selection never defaults to the full input.
    pub fn prepare_batch(&mut self, containers: &[core::ops::Range<usize>]) -> Result<()> {
        self.ensure_idle()?;
        self.selection = Selection::Missing;
        if self.wire.is_null() {
            return Err(Error::InvalidArgument("CUDA workspace needs input".into()));
        }
        let size = self.write_layout(containers)?;
        if !size.fits(self.capacity) {
            let grow = |old: usize, needed: usize, width: usize| {
                if needed <= old {
                    old
                } else {
                    needed.max(old + (old / 4).min((8 << 20) / width))
                }
            };
            let cap = MetadataSize {
                blocks: grow(self.capacity.blocks, size.blocks, size_of::<PlanBlock>()),
                shapes: grow(self.capacity.shapes, size.shapes, size_of::<Node>()),
                symbols: grow(self.capacity.symbols, size.symbols.max(1), 1),
            };
            // SAFETY: no input or metadata borrows survive resizing.
            check(unsafe { pivco_workspace_metadata(self.ctx, cap, &mut self.metadata) })?;
            self.capacity = cap;
            if self.write_layout(containers)? != size {
                return Err(Error::Backend("Inconsistent CUDA plan size".into()));
            }
        }
        self.blocks = size.blocks as u32;
        let m = &self.layout;
        if m.len != 0 {
            // SAFETY: submit uses the same checked layout until input or selection changes.
            check(unsafe {
                pivco_workspace_reserve(self.ctx, self.blocks, m.nodes, m.words, m.len)
            })?;
        }
        self.selection = Selection::Prepared;
        Ok(())
    }

    /// Decode the selected batch, defaulting to one container spanning the
    /// entire input. The GPU writes directly to the returned mapped memory.
    /// Replays reuse metadata and repeat GPU planning and validation.
    pub fn decode_shared(&mut self) -> Result<&[u8]> {
        self.submit()?;
        self.finish()
    }

    /// Queue a decode without waiting for the GPU. Call [`Self::finish`]
    /// before reusing any buffers. Dropping the workspace drains the stream.
    pub fn submit(&mut self) -> Result<()> {
        self.ensure_idle()?;
        if self.selection.needs_preparation()? {
            self.prepare_batch(core::slice::from_ref(&(0..self.len)))?;
        }
        let m = &self.layout;
        if m.len == 0 {
            self.pending = true;
            return Ok(());
        }
        // SAFETY: preparation filled and reserved the exact bindings used
        // by this submission. The pending flag excludes mutation until finish.
        check(unsafe {
            pivco_workspace_submit(
                self.ctx,
                self.blocks,
                m.nodes,
                m.tiles,
                m.words,
                m.root_only,
            )
        })?;
        self.pending = true;
        Ok(())
    }

    /// Test for completion without waiting. Validation happens in [`Self::finish`].
    pub fn is_ready(&self) -> Result<bool> {
        if !self.pending || self.layout.len == 0 {
            return Ok(self.pending);
        }
        let mut ready = false;
        // SAFETY: this workspace owns a recorded event for the pending decode.
        check(unsafe { pivco_workspace_ready(self.ctx, &mut ready) })?;
        Ok(ready)
    }

    /// Collect a completed result without waiting. Returns `None` when
    /// idle or still running. A completed decode is validated and consumed.
    pub fn try_finish(&mut self) -> Result<Option<&[u8]>> {
        if self.is_ready()? {
            self.complete(false).map(Some)
        } else {
            Ok(None)
        }
    }

    /// Wait for the pending decode, validate it and borrow its mapped output.
    pub fn finish(&mut self) -> Result<&[u8]> {
        self.complete(true)
    }

    // The only non-waiting caller has observed completion for this same
    // submission and holds an exclusive borrow through validation.
    fn complete(&mut self, wait: bool) -> Result<&[u8]> {
        if !core::mem::take(&mut self.pending) {
            return Err(Error::InvalidArgument("No pending CUDA decode".into()));
        }
        if self.layout.len == 0 {
            return Ok(&[]);
        }
        let mut output = core::ptr::null();
        // SAFETY: a successful submit recorded the event. We either wait
        // here or already observed its completion in try_finish.
        check(unsafe { pivco_workspace_finish(self.ctx, wait, &mut output) })?;
        // SAFETY: successful validation follows completion of every output
        // write. The borrow prevents resubmission, mutation or deallocation.
        Ok(unsafe { core::slice::from_raw_parts(output, self.layout.len) })
    }
}

impl Drop for CudaWorkspace {
    fn drop(&mut self) {
        // SAFETY: exclusively owned, possibly null after failed creation.
        unsafe { pivco_workspace_destroy(self.ctx) };
    }
}

impl CudaDecoder {
    /// Plans and uploads a borrowed encoded byte view, retaining no borrow of host data.
    pub fn new(view: BytesView<'_>) -> Result<Self> {
        let mut plan = DecodePlan::new(view)?;
        plan.tiles.append(&mut plan.shallow_tiles);
        let tables = tables();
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
