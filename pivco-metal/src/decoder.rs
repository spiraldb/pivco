// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use crate::{
    MetalDevice, bulk,
    device::{Buffer, Pipeline, SHARED, allocate, size as grid, upload},
    schedule::{
        Dispatch, GRID_BYTES, GRIDS, Merge, PACKED_TILES, PASSES, WIDTHS, compact_bitmaps,
        indirect_grids, launch, schedule, staging_depth,
    },
};
use core::ptr::NonNull;
use objc2::{Message, rc::autoreleasepool, runtime::ProtocolObject};
use objc2_metal::*;
use pivco::{
    BytesView, Error, Result,
    gpu::{
        DecodePlan, Node, Tile,
        input::{DeviceLayout, MetadataSize, PlanRun, Selection},
    },
};

type Command = ProtocolObject<dyn MTLCommandBuffer>;
const PRIVATE: MTLResourceOptions = MTLResourceOptions::StorageModePrivate;
const GUARD: usize = 16;

// Leave bounded headroom when a sequence of batches grows slightly.
fn grown(old: usize, required: usize, limit: usize) -> usize {
    required.max(limit.min(old.saturating_add((old / 4).min(8 << 20))))
}

struct Planner {
    queue_stride: usize,
    shapes: Buffer,
    blocks: u32,
    runs: u32,
    root_only: bool,
}

impl MetalDevice {
    fn planned(
        &self,
        input: &DeviceLayout,
        size: MetadataSize,
        bodies: Buffer,
        wire_len: usize,
        old: Option<(MetalDecoder, Planner)>,
    ) -> Result<(MetalDecoder, Planner)> {
        let gpu = &self.0.device;
        let nodes = input.nodes as usize;
        let words = input.words as usize;
        let (mut previous, mut shapes) = old
            .map(|(decoder, planner)| (decoder.buffers.map(Some), Some(planner.shapes)))
            .unwrap_or_default();
        let reserve = |slot: &mut Option<Buffer>, mut bytes: usize, mode| {
            if let Some(buffer) = slot.take() {
                let capacity = buffer.length();
                if capacity >= bytes {
                    return Ok(buffer);
                }
                bytes = grown(capacity, bytes, gpu.maxBufferLength());
            }
            allocate(gpu, bytes, mode)
        };
        // A root or staged subtree owns at most one merge descriptor.
        // All levels share one output length. At most 4 + 16 + 64
        // runs need alignment per block.
        // Rounding each run adds at most one tile and seven scratch bytes.
        let tiles = input.tiles as usize;
        let stride = if input.root_only {
            tiles
        } else {
            tiles + nodes
        };
        let queue_bytes = (input.blocks as usize + GRIDS * stride) * size_of::<Tile>();
        let merge_bytes = nodes * size_of::<Merge>();
        let scratch = if input.root_only {
            0
        } else {
            input.len + 2 * nodes + 8 * (4 + 16 + 64) * input.blocks as usize
        };
        let symbol_bytes = size.symbols + 256 + scratch;
        let limit = gpu.maxBufferLength().min(u32::MAX as usize);
        let scheduled = tiles >= 512
            && self.0.simd_planning
            && self.0.schedule.is_ok()
            && queue_bytes.max(merge_bytes).max(symbol_bytes) <= limit;
        let buffers = [
            bodies,
            reserve(
                &mut previous[1],
                if scheduled {
                    symbol_bytes
                } else {
                    size.symbols
                },
                SHARED,
            )?,
            reserve(&mut previous[2], nodes * size_of::<Node>(), PRIVATE)?,
            // No separate job index list. The parser uses slot 3 for the runs.
            reserve(&mut previous[3], size.runs * size_of::<PlanRun>(), SHARED)?,
            reserve(
                &mut previous[4],
                if scheduled {
                    queue_bytes
                } else {
                    input.blocks as usize * size_of::<Tile>()
                },
                PRIVATE,
            )?,
            self.0.tables.clone(),
            reserve(&mut previous[6], words * 4 + GUARD, PRIVATE)?,
            reserve(&mut previous[7], words * 2, PRIVATE)?,
            reserve(&mut previous[8], input.len + GUARD, SHARED)?,
            reserve(&mut previous[9], GRID_BYTES * (1 + GRIDS), SHARED)?,
            reserve(
                &mut previous[10],
                if scheduled { merge_bytes } else { 0 },
                PRIVATE,
            )?,
        ];
        let shapes = reserve(&mut shapes, size.shapes * size_of::<u32>(), SHARED)?;
        let decoder = MetalDecoder {
            device: self.clone(),
            buffers,
            jobs: nodes,
            has_children: false,
            queues: [[0; 4]; PASSES],
            first: 0,
            scratch: if scheduled { scratch } else { 0 },
            len: input.len,
            counts: [
                input.nodes,
                0, // Dense preparation over descriptors.
                input.tiles,
                wire_len as u32,
                size.symbols as u32,
                input.words,
                input.len as u32,
                input.words,
            ],
            reference: false,
        };
        let planner = Planner {
            queue_stride: if scheduled { stride } else { 0 },
            shapes,
            blocks: input.blocks,
            runs: size.runs as u32,
            root_only: input.root_only,
        };
        Ok((decoder, planner))
    }

    /// Validate framing and stage the original payload. No host borrow survives.
    pub fn prepare(&self, view: BytesView<'_>) -> Result<MetalDecoder> {
        self.prepare_batch(&[view])
    }

    /// Stage independent columns together. The output is their concatenation
    /// in input order, validated as one unit. Dependent traversal passes run in GPU order.
    pub fn prepare_batch(&self, views: &[BytesView<'_>]) -> Result<MetalDecoder> {
        self.stage(views, None)
    }

    fn stage(
        &self,
        views: &[BytesView<'_>],
        previous: Option<[Buffer; 11]>,
    ) -> Result<MetalDecoder> {
        let (mut plan, spans) = DecodePlan::batch(views)?;
        let gpu = &self.0.device;
        let body_len: usize = spans.iter().map(|s| s.len()).sum();
        let original_tiles = plan.tiles.len() + plan.shallow_tiles.len();
        let limit = if self.0.simd.is_ok() {
            gpu.maxBufferLength()
        } else {
            0
        };
        // A slot always keeps the same storage mode. A consumed decoder
        // can donate its buffers without keeping a hidden device-wide pool.
        // Move fitting buffers directly and release undersized ones before
        // asking the driver for replacements, especially the output buffer.
        let mut previous = previous
            .map(|buffers| buffers.map(Some))
            .unwrap_or_default();
        let mut reserve = |slot: usize, bytes: usize, mode| {
            if let Some(old) = previous[slot].take()
                && old.length() >= bytes
            {
                return Ok(old);
            }
            allocate(gpu, bytes, mode)
        };
        let bodies = reserve(0, body_len + GUARD, SHARED)?;
        // SAFETY: private to this call, with room for all spans and the guard.
        let dst = unsafe {
            core::slice::from_raw_parts_mut(bodies.contents().cast::<u8>().as_ptr(), body_len)
        };
        let (expanded, dispatch) = bulk::copy_with(dst, &spans, || {
            let expanded = compact_bitmaps(&mut plan);
            let max_depth = staging_depth(&plan);
            (expanded, schedule(&mut plan, limit, max_depth))
        });
        let words = plan.words as usize;
        let Dispatch {
            merges,
            tiles,
            queues,
            first,
            scratch,
        } = dispatch;
        // The indices match the shader buffer bindings. Shared storage
        // carries host inputs and results. Expanded bitmaps and ranks
        // stay private to the device. Slot 11 holds inline Counts.
        let buffers = [
            bodies,
            reserve(1, plan.symbols.len() + scratch, SHARED)?,
            reserve(2, size_of_val(plan.nodes.as_slice()), SHARED)?,
            reserve(3, size_of_val(plan.bitmaps.as_slice()), SHARED)?,
            reserve(4, size_of_val(tiles.as_slice()), SHARED)?,
            self.0.tables.clone(),
            reserve(6, expanded * 4 + GUARD, PRIVATE)?,
            reserve(7, words * size_of::<u16>(), PRIVATE)?,
            reserve(8, plan.len + GUARD, SHARED)?,
            reserve(9, 4, SHARED)?,
            reserve(10, size_of_val(merges.as_slice()), SHARED)?,
        ];
        upload(&buffers[1], &plan.symbols);
        upload(&buffers[2], &plan.nodes);
        upload(&buffers[3], &plan.bitmaps);
        upload(&buffers[4], &tiles);
        upload(&buffers[10], &merges);
        Ok(MetalDecoder {
            device: self.clone(),
            buffers,
            jobs: plan.bitmaps.len(),
            // A single split has no child routing bits to reuse.
            has_children: merges
                .iter()
                .any(|m| m.branches.iter().any(|b| b[0] != u32::MAX)),
            queues,
            first,
            scratch,
            len: plan.len,
            counts: [
                plan.nodes.len() as u32,
                plan.bitmaps.len() as u32,
                original_tiles as u32,
                body_len as u32,
                plan.symbols.len() as u32,
                plan.words,
                plan.len as u32,
                expanded as u32,
            ],
            reference: false,
        })
    }
}

enum Pending {
    Idle,
    Empty,
    Running(crate::device::Command),
    External(crate::device::Command),
}

/// Reusable GPU planner for serialized containers. Both the input and the
/// validated output are Metal shared allocations. The workspace retains
/// scratch buffers and grows only the slots that no longer fit.
pub struct MetalWorkspace {
    device: MetalDevice,
    wire: Option<Buffer>,
    len: usize,
    layout: DeviceLayout,
    cached: Option<(MetalDecoder, Planner)>,
    selection: Selection,
    pending: Pending,
}

impl MetalWorkspace {
    /// Share the device's pipelines, queue and static entropy tables.
    pub fn new(device: &MetalDevice) -> Self {
        Self {
            device: device.clone(),
            wire: None,
            len: 0,
            layout: DeviceLayout::default(),
            cached: None,
            selection: Selection::Missing,
            pending: Pending::Idle,
        }
    }

    fn ensure_idle(&mut self) -> Result<()> {
        // The caller may have validated through Submission and released
        // the borrow. Dropping the borrow alone does not imply completion.
        if matches!(self.pending, Pending::External(_)) && self.is_ready()? {
            self.pending = Pending::Idle;
        }
        if !matches!(self.pending, Pending::Idle) {
            return Err(Error::InvalidArgument(
                "Finish the pending Metal decode first".into(),
            ));
        }
        Ok(())
    }

    /// Fill this slice directly from the data source. Contents are unspecified
    /// when reused. Taking the slice invalidates cached directory metadata.
    pub fn input_mut(&mut self, len: usize) -> Result<&mut [u8]> {
        self.ensure_idle()?;
        if len > u32::MAX as usize - GUARD {
            return Err(Error::LimitExceeded("Metal input too large".into()));
        }
        let capacity = self.wire.as_ref().map_or(0, |b| b.length());
        if capacity < len + GUARD {
            let gpu = &self.device.0.device;
            self.wire = Some(allocate(
                gpu,
                grown(capacity, len + GUARD, gpu.maxBufferLength()),
                SHARED,
            )?);
        }
        self.selection = Selection::WholeInput;
        self.len = len;
        let wire = self.wire.as_ref().unwrap();
        // SAFETY: Metal initializes new shared buffers to zero. All prior GPU
        // use has completed. This exclusive borrow excludes a new submission.
        Ok(unsafe { core::slice::from_raw_parts_mut(wire.contents().cast::<u8>().as_ptr(), len) })
    }

    // Only called while idle. These three SHARED bindings were allocated
    // separately and no outstanding submission can read or write them.
    fn write_layout(
        layout: &mut DeviceLayout,
        wire: &[u8],
        containers: &[core::ops::Range<usize>],
        (decoder, planner): &mut (MetalDecoder, Planner),
    ) -> Result<(MetadataSize, bool)> {
        fn slots<T>(buffer: &mut Buffer) -> &mut [core::mem::MaybeUninit<T>] {
            let ptr = buffer
                .contents()
                .cast::<core::mem::MaybeUninit<T>>()
                .as_ptr();
            assert!(ptr.is_aligned());
            // SAFETY: the idle workspace owns this shared buffer exclusively.
            // Only whole records are exposed, without assuming initialized data.
            unsafe { core::slice::from_raw_parts_mut(ptr, buffer.length() / size_of::<T>()) }
        }
        let [_, symbols, _, runs, ..] = &mut decoder.buffers;
        let runs = slots::<PlanRun>(runs);
        let shapes = slots::<u32>(&mut planner.shapes);
        let symbols = slots::<u8>(symbols);
        let size = layout.parse_into(wire, containers, runs, shapes, symbols)?;
        let fits = size.fits(MetadataSize {
            runs: runs.len(),
            shapes: shapes.len(),
            symbols: symbols.len(),
        });
        Ok((size, fits))
    }

    /// Select complete serialized containers in output order. Gaps are allowed.
    /// If preparation fails, retry with valid ranges or supply new input
    /// before submitting. A failed selection never defaults to the full input.
    pub fn prepare_batch(&mut self, containers: &[core::ops::Range<usize>]) -> Result<()> {
        self.ensure_idle()?;
        self.selection = Selection::Missing;
        let wire = self
            .wire
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("Metal workspace needs input".into()))?;
        // SAFETY: input_mut reserved len + GUARD bytes and the writer's borrow ended.
        let bytes =
            unsafe { core::slice::from_raw_parts(wire.contents().cast::<u8>().as_ptr(), self.len) };
        // On a warm batch, write each record once directly at its binding.
        // On growth, count even the records that did not fit, reserve all
        // slots together and regenerate the metadata into the new storage.
        let (size, fits) = if let Some(cached) = self.cached.as_mut() {
            Self::write_layout(&mut self.layout, bytes, containers, cached)?
        } else {
            (
                self.layout
                    .parse_into(bytes, containers, &mut [], &mut [], &mut [])?,
                false,
            )
        };
        if self.layout.len != 0 {
            // Growing the scratch suffix can replace the symbol allocation
            // even when the alphabet itself fits. Rewrite on any such growth.
            let old_symbols = self.cached.as_ref().map(|(d, _)| d.buffers[1].length());
            let mut cached = self.device.planned(
                &self.layout,
                size,
                wire.clone(),
                self.len,
                self.cached.take(),
            )?;
            if !fits || old_symbols != Some(cached.0.buffers[1].length()) {
                let written = Self::write_layout(&mut self.layout, bytes, containers, &mut cached)?;
                if written != (size, true) {
                    return Err(Error::Backend("Inconsistent Metal plan size".into()));
                }
            }
            self.cached = Some(cached);
        }
        self.selection = Selection::Prepared;
        Ok(())
    }

    /// Decode the selected batch, defaulting to one container spanning the
    /// entire input. The GPU writes directly to the returned shared memory.
    /// Replays reuse metadata and repeat GPU planning and validation.
    pub fn decode_shared(&mut self) -> Result<&[u8]> {
        self.submit()?;
        self.finish()
    }

    /// Record into a caller's command buffer, with no internal command
    /// allocation, commit or wait. Empty input records nothing and returns
    /// `None`. Validate the submission after completion. Reuse is blocked
    /// until the command reaches a terminal state, even if the submission
    /// is dropped. The caller is responsible for committing the command.
    ///
    /// # Safety
    /// Follow the command and resource lifetime rules of [`MetalDecoder::encode`].
    /// Keep this workspace alive and exclusively reserved until completion,
    /// including on a later failure to encode other work in the same command.
    pub unsafe fn encode<'a>(&'a mut self, command: &'a Command) -> Result<Option<Submission<'a>>> {
        self.ensure_idle()?;
        if self.selection.needs_preparation()? {
            self.prepare_batch(core::slice::from_ref(&(0..self.len)))?;
        }
        if self.layout.len == 0 {
            return Ok(None);
        }
        let (decoder, planner) = self.cached.as_ref().unwrap();
        decoder.record_serial(command, 1, Some(planner))?;
        self.pending = Pending::External(command.retain());
        Ok(Some(Submission { decoder, command }))
    }

    /// Queue a decode without waiting for the GPU. Call [`Self::finish`]
    /// before reusing any buffers. Dropping the workspace waits for completion.
    pub fn submit(&mut self) -> Result<()> {
        self.ensure_idle()?;
        if self.selection.needs_preparation()? {
            self.prepare_batch(core::slice::from_ref(&(0..self.len)))?;
        }
        if self.layout.len == 0 {
            self.pending = Pending::Empty;
            return Ok(());
        }
        let (decoder, planner) = self.cached.as_ref().unwrap();
        autoreleasepool(|_| {
            let command = self.device.0.command()?;
            decoder.record_serial(&command, 1, Some(planner))?;
            command.commit();
            self.pending = Pending::Running(command);
            Ok(())
        })
    }

    /// Test for completion without waiting. Validation happens in [`Self::finish`].
    pub fn is_ready(&self) -> Result<bool> {
        Ok(match &self.pending {
            Pending::Idle => false,
            Pending::Empty => true,
            Pending::Running(command) | Pending::External(command) => matches!(
                command.status(),
                MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
            ),
        })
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

    /// Wait for the pending decode, validate it and borrow its shared output.
    pub fn finish(&mut self) -> Result<&[u8]> {
        self.complete(true)
    }

    // The only non-waiting caller has observed completion for this same
    // submission and holds an exclusive borrow through validation.
    fn complete(&mut self, wait: bool) -> Result<&[u8]> {
        if let Pending::External(command) = &self.pending
            && matches!(
                command.status(),
                MTLCommandBufferStatus::NotEnqueued | MTLCommandBufferStatus::Enqueued
            )
        {
            return Err(Error::InvalidArgument(
                "Commit the external Metal command before waiting".into(),
            ));
        }
        let command = match core::mem::replace(&mut self.pending, Pending::Idle) {
            Pending::Idle => return Err(Error::InvalidArgument("No pending Metal decode".into())),
            Pending::Empty => return Ok(&[]),
            Pending::Running(command) | Pending::External(command) => command,
        };
        let (decoder, _) = self.cached.as_ref().unwrap();
        if wait {
            command.waitUntilCompleted();
        }
        decoder.validate(&command)?;
        // SAFETY: successful validation follows completion of all writes.
        // The exclusive borrow prevents replacement or resubmission.
        Ok(unsafe {
            core::slice::from_raw_parts(
                decoder.buffers[8].contents().cast::<u8>().as_ptr(),
                decoder.len,
            )
        })
    }
}

impl Drop for MetalWorkspace {
    fn drop(&mut self) {
        match &self.pending {
            Pending::Running(command) => command.waitUntilCompleted(),
            // The caller owns commit. Never wait on an uncommitted buffer.
            Pending::External(command)
                if matches!(
                    command.status(),
                    MTLCommandBufferStatus::Committed | MTLCommandBufferStatus::Scheduled
                ) =>
            {
                command.waitUntilCompleted()
            }
            _ => {}
        }
    }
}

/// A resident, reusable column. Repeated decodes recompute every bitmap and rank.
pub struct MetalDecoder {
    device: MetalDevice,
    buffers: [Buffer; 11],
    jobs: usize,
    has_children: bool,
    queues: [[usize; 4]; PASSES],
    first: usize,
    scratch: usize,
    len: usize,
    counts: [u32; 8],
    reference: bool,
}

/// A decode recorded in a specific command buffer. Borrowing the decoder
/// prevents restaging while the submission is being validated.
#[must_use = "check the recorded decode after command completion"]
pub struct Submission<'a> {
    decoder: &'a MetalDecoder,
    command: &'a Command,
}

impl Submission<'_> {
    /// Access the output for subsequent work in this command buffer.
    /// Only the first batch-length bytes belong to this decode.
    pub fn output(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.decoder.buffers[8]
    }

    /// Borrow the exact decoded range after completion and validation.
    /// Does not commit or wait for the caller's command buffer.
    pub fn validated_bytes(&self) -> Result<&[u8]> {
        self.validate()?;
        // SAFETY: the encode contract excludes mutation or reuse, and
        // validation verified command completion and the device error flag.
        Ok(unsafe {
            core::slice::from_raw_parts(
                self.output().contents().cast::<u8>().as_ptr(),
                self.decoder.len,
            )
        })
    }

    /// Check the recorded command's completion and the shader's validation status.
    pub fn validate(&self) -> Result<()> {
        self.decoder.validate(self.command)
    }
}

impl MetalDecoder {
    /// Plan and upload a view, retaining no borrow of host data.
    pub fn new(device: &MetalDevice, view: BytesView<'_>) -> Result<Self> {
        device.prepare(view)
    }

    /// Replace all columns while reusing allocations that still fit.
    /// Plans and payloads are rebuilt even for identical inputs. The new
    /// decoder uses automatic kernel selection and retains no host borrows.
    pub fn restage_batch(self, views: &[BytesView<'_>]) -> Result<Self> {
        self.device.stage(views, Some(self.buffers))
    }

    /// Force the checked scalar Metal kernels on the same resident buffers.
    /// Passing false restores automatic selection.
    pub fn set_reference(&mut self, reference: bool) {
        self.reference = reference;
    }

    /// True if this decoder will use the SIMD-group implementation.
    pub fn uses_simd(&self) -> bool {
        !self.reference && self.device.0.simd.is_ok()
    }

    /// Bitmap and rank allocations plus active temporary runs, excluding driver overhead.
    pub fn scratch_bytes(&self) -> usize {
        self.buffers[6].length() + self.buffers[7].length() + self.scratch
    }

    fn record(&mut self, command: &Command, repeats: u32) -> Result<()> {
        let ctx = &self.device.0;
        let large = self.counts[2] as usize >= PACKED_TILES;
        let parallel = ctx
            .simd
            .as_ref()
            .ok()
            .filter(|_| !self.reference)
            .map(|variants| &variants[usize::from(large)]);
        let Some((prep, walk)) = parallel else {
            return self.record_serial(command, repeats, None);
        };
        // Only overlap independent queues in large batches.
        let concurrent = large;
        let encoder = if concurrent {
            command.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
        } else {
            command.computeCommandEncoder()
        }
        .ok_or_else(|| Error::Backend("Metal compute encoder unavailable".into()))?;
        // SAFETY: the previous submission is complete. Shared status is sticky
        // across timing repetitions so a later success can't hide an error.
        unsafe { self.buffers[9].contents().cast::<u32>().write(0) };
        for (index, buffer) in self.buffers.iter().enumerate() {
            // SAFETY: buffers match the shader bindings in order, and remain
            // live without host modification through command completion.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
        }
        // SAFETY: Metal copies the eight u32 fields of Counts during encoding.
        unsafe {
            encoder.setBytes_length_atIndex(
                NonNull::from(&self.counts).cast(),
                size_of_val(&self.counts),
                11,
            )
        };
        for repeat in 0..repeats {
            if concurrent && repeat != 0 {
                // Finish all readers before reusing the rank and bitmap buffers.
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
            if self.jobs != 0 {
                // One SIMD group per bitmap.
                encoder.setComputePipelineState(prep);
                encoder.dispatchThreadgroups_threadsPerThreadgroup(grid(self.jobs), grid(32));
            }
            let mut offset = self.first;
            let mut pending = self.jobs != 0;
            for pass in self.queues.iter().rev() {
                if *pass == [0; 4] {
                    continue;
                }
                // Wait for validation and for any temporary runs produced
                // by the previous pass. Within a pass all writes are disjoint.
                if concurrent && pending {
                    encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                }
                pending = true;
                for (queue, &tiles) in pass.iter().enumerate() {
                    if tiles == 0 {
                        continue;
                    }
                    let (pipeline, groups, threads) = launch(queue, tiles, self.has_children);
                    encoder.setComputePipelineState(&walk[pipeline]);
                    // SAFETY: schedule concatenates these disjoint runs at
                    // 16-byte tile boundaries. Reset the first offset on every pass.
                    unsafe { encoder.setBufferOffset_atIndex(offset * size_of::<Tile>(), 4) };
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(grid(groups), grid(threads));
                    offset += tiles;
                }
            }
        }
        encoder.endEncoding();
        Ok(())
    }

    // The scalar reference and device-planned decode both use a single
    // list of tiles. SIMD stages share one serial encoder and its bindings.
    fn record_serial(
        &self,
        command: &Command,
        repeats: u32,
        planner: Option<&Planner>,
    ) -> Result<()> {
        let ctx = &self.device.0;
        // SAFETY: the previous submission is complete. Shared status is sticky
        // across timing repetitions so a later success can't hide an error.
        unsafe { self.buffers[9].contents().cast::<u32>().write(0) };
        let bind = |plan: Option<&Planner>| {
            let encoder = command
                .computeCommandEncoder()
                .ok_or_else(|| Error::Backend("Metal compute encoder unavailable".into()))?;
            for (index, buffer) in self.buffers.iter().enumerate() {
                // SAFETY: buffers match the shader bindings in order, and remain
                // live without host modification through command completion.
                unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) };
            }
            // SAFETY: Metal copies the eight u32 fields of Counts during encoding.
            unsafe {
                encoder.setBytes_length_atIndex(
                    NonNull::from(&self.counts).cast(),
                    size_of_val(&self.counts),
                    11,
                )
            };
            if let Some(plan) = plan {
                // SAFETY: slot 12 holds the checked templates through completion.
                unsafe { encoder.setBuffer_offset_atIndex(Some(&plan.shapes), 0, 12) };
            }
            // SAFETY: Metal copies the block and run counts. Zero selects
            // the explicit tiles used by a host-planned scalar decoder.
            let counts = planner.map_or([0, 0], |plan| [plan.blocks, plan.runs]);
            unsafe {
                encoder.setBytes_length_atIndex(
                    NonNull::from(&counts).cast(),
                    size_of_val(&counts),
                    15,
                )
            };
            Ok::<_, Error>(encoder)
        };
        let dispatch = |encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
                        pipeline: &Pipeline,
                        groups: usize,
                        threads: usize| {
            encoder.setComputePipelineState(pipeline);
            encoder.dispatchThreadgroups_threadsPerThreadgroup(grid(groups), grid(threads));
        };
        if let Some(plan) = planner {
            let count = plan.blocks as usize;
            let simd = |pipeline: &Pipeline| {
                ctx.simd_planning
                    && pipeline.threadExecutionWidth() == 32
                    && pipeline.maxTotalThreadsPerThreadgroup() >= 32
            };
            let walk = ctx.planned_walk.as_ref().ok().filter(|p| simd(p));
            let parallel = ctx.simd.as_ref().ok().zip(walk);
            let fused = ctx
                .plan_prepare
                .as_ref()
                .ok()
                .filter(|p| parallel.is_some() && plan.root_only && simd(p));
            // Resolve the fallback before opening an encoder. Pipeline
            // creation failures must not disable host-planned decoding.
            let grouped = fused.or_else(|| ctx.planner.as_ref().ok().filter(|p| simd(p)));
            let (parser, groups, width) = if let Some(grouped) = grouped {
                (grouped, count, 32)
            } else {
                let serial = ctx.serial_planner.as_ref().map_err(Clone::clone)?;
                let width = serial.threadExecutionWidth();
                (serial, count.div_ceil(width), width)
            };
            let encoder = bind(Some(plan))?;
            let scheduler = ctx
                .schedule
                .as_ref()
                .ok()
                .filter(|_| plan.queue_stride != 0);
            let queued = scheduler.is_some() && parallel.is_some();
            let paired = queued && self.counts[2] as usize >= PACKED_TILES && fused.is_none();
            if queued {
                let mut grids = [[0u32, 1, 1, 0]; GRIDS + 1];
                grids[0] = [0, plan.queue_stride as u32, 0, 0];
                upload(&self.buffers[9], &grids);
            }
            dispatch(&encoder, parser, groups, width);
            if let Some((variants, walk)) = parallel {
                if fused.is_none() {
                    dispatch(&encoder, &variants[usize::from(paired)].0, self.jobs, 32);
                }
                if let Some(schedule) = scheduler {
                    let width = schedule.threadExecutionWidth();
                    dispatch(&encoder, schedule, count.max(256).div_ceil(width), width);
                    let pipelines = &variants[usize::from(paired)].1;
                    for (pipeline, offset, grid_offset) in indirect_grids(
                        count,
                        self.counts[2] as usize,
                        plan.queue_stride,
                        plan.root_only,
                    ) {
                        encoder.setComputePipelineState(&pipelines[pipeline]);
                        // SAFETY: schedule_blocks appends disjoint runs within each
                        // queue's capacity. A serial encoder orders the GPU writes
                        // to the grid, tile records and any temporary symbols.
                        unsafe {
                            encoder.setBufferOffset_atIndex(offset, 4);
                            encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                                &self.buffers[9], grid_offset, grid(WIDTHS[pipeline]));
                        }
                    }
                } else {
                    dispatch(&encoder, walk, self.counts[2] as usize * 4, 32);
                }
                encoder.endEncoding();
                return Ok(());
            }
            encoder.endEncoding();
        }
        // Keep scalar stages separate. With shader validation on the Apple
        // Paravirtual device, scalar decode following prepare in one encoder
        // wrote no output and set no error.
        let width = ctx.prepare.threadExecutionWidth();
        for _ in 0..repeats {
            if self.jobs != 0 {
                let encoder = bind(None)?;
                dispatch(&encoder, &ctx.prepare, self.jobs.div_ceil(width), width);
                encoder.endEncoding();
            }
            if self.counts[2] != 0 {
                let encoder = bind(None)?;
                dispatch(
                    &encoder,
                    &ctx.decode,
                    self.counts[2] as usize,
                    ctx.decode.threadExecutionWidth(),
                );
                encoder.endEncoding();
            }
        }
        Ok(())
    }

    /// Append a decode to a caller's command buffer. Subsequent GPU work
    /// may read only the sum of the current views' lengths. The rest of the
    /// buffer includes guard space and can contain data from a prior batch.
    /// Check [`Submission::validate`] after completion before accepting derived results.
    /// Failed validation may leave stale bytes from an earlier batch.
    ///
    /// # Safety
    /// Use a fresh recording command buffer on this device with retained references.
    /// Keep the decoder alive and exclusively reserved until completion. Do not
    /// mutate its output or access it from other submissions. Any retained
    /// output must no longer be in use before resubmitting or restaging.
    /// GPU consumers submitted before validation must be safe for arbitrary
    /// output bytes, even if a previous batch used the same storage.
    pub unsafe fn encode<'a>(&'a mut self, command: &'a Command) -> Result<Submission<'a>> {
        self.record(command, 1)?;
        Ok(Submission {
            decoder: self,
            command,
        })
    }

    /// Check a completed submission for driver errors and invalid entropy streams.
    fn validate(&self, command: &Command) -> Result<()> {
        crate::device::check_completed(command)?;
        // SAFETY: synchronized by waitUntilCompleted or the encode caller's contract.
        if unsafe { self.buffers[9].contents().cast::<u32>().read() } != 0 {
            return Err(Error::InvalidData(
                "Invalid framing, bitmap, rank population or rANS stream".into(),
            ));
        }
        Ok(())
    }

    /// Decode and borrow the synchronized shared output without a CPU copy.
    /// The mutable borrow keeps the allocation alive and prevents resubmission.
    pub fn decode_shared(&mut self) -> Result<&[u8]> {
        Ok(self.run(1, false)?.0)
    }

    /// Synchronously decode. On error the destination is unchanged.
    pub fn decode_into(&mut self, output: &mut [u8]) -> Result<()> {
        let actual = output.len();
        let dst = output.get_mut(..self.len).ok_or(Error::OutputLength {
            required: self.len,
            actual,
        })?;
        bulk::copy(dst, &[self.decode_shared()?]);
        Ok(())
    }

    /// Average resident GPU seconds per decode, excluding submission and readback.
    pub fn time_device(&mut self, repetitions: u32, output: &mut [u8]) -> Result<f64> {
        let actual = output.len();
        let dst = output.get_mut(..self.len).ok_or(Error::OutputLength {
            required: self.len,
            actual,
        })?;
        let (bytes, elapsed) = self.run(repetitions, true)?;
        if !bytes.is_empty() && (!elapsed.is_finite() || elapsed <= 0.) {
            return Err(Error::Backend(
                "Metal did not report a positive GPU duration".into(),
            ));
        }
        bulk::copy(dst, &[bytes]);
        Ok(elapsed)
    }

    fn run(&mut self, repetitions: u32, timed: bool) -> Result<(&[u8], f64)> {
        if repetitions == 0 {
            return Err(Error::InvalidArgument("Need positive repetitions".into()));
        }
        if self.len == 0 {
            return Ok((&[], 0.0));
        }
        autoreleasepool(|_| {
            let command = self.device.0.command()?;
            let ptr = self.buffers[8].contents().cast::<u8>().as_ptr();
            if timed {
                // SAFETY: the exclusively held output includes GUARD extra bytes.
                unsafe { ptr.write_bytes(0xa5, self.len + GUARD) };
            }
            self.record(&command, repetitions)?;
            command.commit();
            command.waitUntilCompleted();
            self.validate(&command)?;
            // SAFETY: GPU writes are complete. The shared output covers len + GUARD.
            let bytes = unsafe { core::slice::from_raw_parts(ptr, self.len + GUARD) };
            if timed && bytes[self.len..] != [0xa5; GUARD] {
                return Err(Error::Backend("Metal overran output".into()));
            }
            Ok((
                &bytes[..self.len],
                if timed {
                    (command.GPUEndTime() - command.GPUStartTime()) / f64::from(repetitions)
                } else {
                    0.0
                },
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pivco::{ByteOptions, EncodedBytes};

    #[test]
    #[ignore = "requires a Metal device"]
    fn workspaces_share_caller_command() -> Result<()> {
        let device = MetalDevice::system_default()?.unwrap();
        if device.0.simd.is_ok() {
            assert!(device.0.schedule.is_ok());
        }
        let mut a = MetalWorkspace::new(&device);
        let mut b = MetalWorkspace::new(&device);
        let wire = include_bytes!("../../tests/golden/v1/block_32768.pvco");
        let expected = EncodedBytes::from_bytes(wire)?.as_view().decode()?;
        for workspace in [&mut a, &mut b] {
            workspace.input_mut(wire.len())?.copy_from_slice(wire);
            workspace.prepare_batch(core::slice::from_ref(&(0..wire.len())))?;
        }
        let command = device.0.command()?;
        // SAFETY: both workspaces stay live and reserved for this command
        // until completion. The command retains both sets of resources.
        let (first, second) =
            unsafe { (a.encode(&command)?.unwrap(), b.encode(&command)?.unwrap()) };
        assert!(first.validated_bytes().is_err());
        command.commit();
        command.waitUntilCompleted();
        assert_eq!(first.validated_bytes()?, expected);
        assert_eq!(second.validated_bytes()?, expected);
        assert_eq!(a.decode_shared()?, expected);

        let command = device.0.command()?;
        // SAFETY: the guard rejects reuse until the command completes.
        let _ = unsafe { a.encode(&command)? };
        assert!(a.input_mut(1).is_err());
        assert!(a.prepare_batch(&[]).is_err());
        assert!(a.submit().is_err());
        assert!(a.finish().is_err());
        assert!(a.try_finish()?.is_none());
        command.commit();
        assert_eq!(a.finish()?, expected);
        Ok(())
    }

    #[test]
    #[ignore = "requires a Metal device"]
    fn device_plan_scalar_fallback() -> Result<()> {
        let mut device = MetalDevice::system_default()?.unwrap();
        let context = alloc::rc::Rc::get_mut(&mut device.0).unwrap();
        context.simd_planning = false;
        let data: alloc::vec::Vec<_> = (0..65541).map(|i| u8::from(i % 43 < 2)).collect();
        let encoded = EncodedBytes::encode_with_options(&data, ByteOptions::pha())?;
        let wire = encoded.to_bytes()?;
        let mut workspace = MetalWorkspace::new(&device);
        workspace.input_mut(wire.len())?.copy_from_slice(&wire);
        assert_eq!(workspace.decode_shared()?, data);
        Ok(())
    }

    #[test]
    #[ignore = "requires a Metal device"]
    fn first_decode_writes_every_byte() -> Result<()> {
        let device = MetalDevice::system_default()?.unwrap();
        // rANS, sparse and raw bitmaps, each expanded or ranked by `prepare`.
        // A fresh decoder has no earlier bitmap, rank or output bytes that
        // could stand in for a kernel that did not run.
        let flag = |period| move |i: usize| u8::from(i % period < 2);
        let cases = [
            ((0..65541).map(flag(43)).collect(), ByteOptions::pha()),
            ((0..65541).map(flag(1000)).collect(), ByteOptions::pha()),
            (
                (0..65541).map(|i| (i % 3) as u8).collect(),
                ByteOptions::ph(),
            ),
        ];
        for (data, opts) in cases {
            let data: alloc::vec::Vec<u8> = data;
            let encoded = EncodedBytes::encode_with_options(&data, opts)?;
            for reference in [false, true] {
                let mut decoder = device.prepare(encoded.as_view())?;
                decoder.set_reference(reference);
                assert_ne!(decoder.jobs, 0);
                let mut out = alloc::vec![0x5a; data.len()];
                decoder.time_device(1, &mut out)?;
                assert_eq!(out, data);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a Metal device"]
    fn restage_overwrites_every_byte_in_the_same_buffer() -> Result<()> {
        let device = MetalDevice::system_default()?.unwrap();
        let flags: alloc::vec::Vec<_> = (0..65541).map(|i| u8::from(i % 43 < 2)).collect();
        let flipped: alloc::vec::Vec<_> = flags.iter().map(|v| v ^ 1).collect();
        let first = EncodedBytes::encode_with_options(&flags, ByteOptions::pha())?;
        let second = EncodedBytes::encode_with_options(&flipped, ByteOptions::pha())?;
        let mut decoder = device.prepare(first.as_view())?;
        assert_eq!(decoder.decode_shared()?, flags);
        let output = decoder.buffers[8].clone();
        decoder = decoder.restage_batch(&[second.as_view()])?;
        assert!(core::ptr::eq(&*output, &*decoder.buffers[8]));
        assert_eq!(decoder.decode_shared()?, flipped);
        Ok(())
    }

    #[test]
    #[ignore = "requires a Metal device"]
    fn consume_resident_output_and_reuse_after_completion() -> Result<()> {
        let device = MetalDevice::system_default()?.unwrap();
        let encoded = EncodedBytes::encode_with_options(&[3, 7, 3, 7], ByteOptions::ph())?;
        let mut decoder = device.prepare(encoded.as_view())?;
        let command = device.0.queue.commandBuffer().unwrap();
        let copy = allocate(&device.0.device, 4, SHARED)?;
        // SAFETY: a fresh command retains all resources. Only the blit below
        // reads the result before the CPU waits and checks both statuses.
        let submission = unsafe { decoder.encode(&command)? };
        assert!(submission.validate().is_err());
        let output = submission.output();
        let blit = command.blitCommandEncoder().unwrap();
        // SAFETY: both buffers cover four bytes and do not overlap.
        unsafe {
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(output, 0, &copy, 0, 4)
        };
        blit.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        submission.validate()?;
        // SAFETY: the command completed a four-byte copy into shared storage.
        assert_eq!(
            unsafe { copy.contents().cast::<[u8; 4]>().read() },
            [3, 7, 3, 7]
        );
        assert_eq!(decoder.decode_shared()?, &[3, 7, 3, 7]);
        let mut host = [0; 4];
        decoder.decode_into(&mut host)?;
        assert_eq!(host, [3, 7, 3, 7]);
        Ok(())
    }
}
