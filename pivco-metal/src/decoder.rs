// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use crate::{
    MetalDevice,
    device::{Buffer, Pipeline, finish, size},
};
use alloc::vec::Vec;
use core::ptr;
use objc2::rc::autoreleasepool;
use objc2_foundation::NSRange;
use objc2_metal::*;
use pivco::{BytesView, Error, Result, gpu::DecodePlan};

/// Prepared byte stream with resident buffers. Calls synchronize before returning.
/// The device can be shared across decoders. A decoder has one exclusive workspace.
pub struct MetalDecoder {
    device: MetalDevice,
    buffers: [Buffer; 8],
    jobs: Buffer,
    counts: [u32; 7],
    prepare: Pipeline,
    decode: Pipeline,
}

fn words(values: impl IntoIterator<Item = u32>) -> Vec<u8> {
    values.into_iter().flat_map(u32::to_le_bytes).collect()
}

impl MetalDecoder {
    /// Plan and upload a view. The decoder keeps its own copy of all input data.
    pub fn new(device: &MetalDevice, view: BytesView<'_>) -> Result<Self> {
        autoreleasepool(|_| {
            let mut plan = DecodePlan::new(view)?;
            plan.tiles.append(&mut plan.shallow_tiles);
            let counts = [
                u32::try_from(plan.nodes.len())
                    .map_err(|_| Error::new("Metal node count overflow"))?,
                u32::try_from(plan.bitmaps.len())
                    .map_err(|_| Error::new("Metal job count overflow"))?,
                u32::try_from(plan.tiles.len())
                    .map_err(|_| Error::new("Metal tile count overflow"))?,
                view.bodies().len() as u32,
                plan.symbols.len() as u32,
                plan.words,
                plan.len as u32,
            ];
            let ctx = &device.0;
            let nodes = ctx.upload(&words(plan.nodes.iter().flat_map(|n| {
                [
                    n.kind,
                    n.n,
                    n.src,
                    n.aux,
                    n.left,
                    n.right,
                    n.rank,
                    n.expected_right,
                ]
            })))?;
            let tiles = ctx.upload(&words(
                plan.tiles.iter().flat_map(|t| [t.root, t.pos, t.out, t.n]),
            ))?;
            let buffers = [
                nodes,
                tiles,
                ctx.upload(view.bodies())?,
                ctx.upload(&plan.symbols)?,
                ctx.buffer((plan.words as usize * 8).max(8))?,
                ctx.buffer(4)?,
                ctx.upload(&words(counts))?,
                ctx.buffer(plan.len.next_multiple_of(4))?,
            ];
            Ok(Self {
                device: device.clone(),
                buffers,
                jobs: ctx.upload(&words(plan.bitmaps))?,
                counts,
                prepare: ctx.prepare.clone(),
                decode: ctx.decode.clone(),
            })
        })
    }

    /// Decode and check device errors before copying bytes to the caller.
    /// A failure leaves the caller's output untouched, including its tail.
    pub fn decode_into(&mut self, output: &mut [u8]) -> Result<()> {
        self.run(1, output).map(|_| ())
    }

    /// Return mean GPU seconds per decode from one command buffer with repeated
    /// preparation and traversal. Excludes staging, submission and readback.
    /// Checks the output of that command buffer before returning its timestamp.
    /// Empty columns return zero without submitting work.
    pub fn time_device(&mut self, repeats: u32, output: &mut [u8]) -> Result<f64> {
        let seconds = self.run(repeats, output)?;
        if self.counts[6] != 0 && (!seconds.is_finite() || seconds <= 0.) {
            return Err(Error::new("Metal did not report a positive GPU duration"));
        }
        Ok(seconds)
    }

    fn run(&mut self, repeats: u32, output: &mut [u8]) -> Result<f64> {
        if repeats == 0 || output.len() < self.counts[6] as usize {
            return Err(Error::new(
                "Metal needs positive repeats and a full output buffer",
            ));
        }
        if self.counts[6] == 0 {
            return Ok(0.);
        }
        autoreleasepool(|_| {
            let command = self.device.0.command()?;
            let blit = command
                .blitCommandEncoder()
                .ok_or_else(|| Error::new("Metal blit allocation failed"))?;
            // Buffers are exclusively owned and covered by the ranges. The tracked
            // command buffer orders these writes before compute reads.
            {
                blit.fillBuffer_range_value(&self.buffers[5], NSRange::new(0, 4), 0);
                blit.fillBuffer_range_value(
                    &self.buffers[7],
                    NSRange::new(0, self.buffers[7].length()),
                    0xa5,
                );
            }
            blit.endEncoding();
            finish(&command)?;
            let command = self.device.0.command()?;
            for _ in 0..repeats {
                if self.counts[1] > 0 {
                    self.dispatch(
                        &command,
                        &self.prepare,
                        &[
                            &self.buffers[0],
                            &self.jobs,
                            &self.buffers[2],
                            &self.device.0.tables,
                            &self.buffers[4],
                            &self.buffers[5],
                            &self.buffers[6],
                        ],
                        self.counts[1] as usize,
                        false,
                    )?;
                }
                if self.counts[2] > 0 {
                    self.dispatch(
                        &command,
                        &self.decode,
                        &self.buffers.iter().collect::<Vec<_>>(),
                        self.counts[2] as usize,
                        true,
                    )?;
                }
            }
            finish(&command)?;
            // SAFETY: the command completed all writes. No device writer is in flight.
            if unsafe { self.buffers[5].contents().cast::<u32>().as_ptr().read() } != 0 {
                return Err(Error::new("corrupt Pivco bitmap or traversal on Metal"));
            }
            let len = self.counts[6] as usize;
            // SAFETY: completion established CPU visibility, the private allocation covers len,
            // output is disjoint host memory with sufficient capacity, and no GPU writer is active.
            unsafe {
                ptr::copy_nonoverlapping(
                    self.buffers[7].contents().cast::<u8>().as_ptr(),
                    output.as_mut_ptr(),
                    len,
                )
            };
            Ok((command.GPUEndTime() - command.GPUStartTime()) / f64::from(repeats))
        })
    }

    fn dispatch(
        &self,
        command: &crate::device::Command,
        pipeline: &Pipeline,
        buffers: &[&Buffer],
        count: usize,
        per_tile: bool,
    ) -> Result<()> {
        let encoder = command
            .computeCommandEncoder()
            .ok_or_else(|| Error::new("Metal compute allocation failed"))?;
        encoder.setComputePipelineState(pipeline);
        for (slot, buffer) in buffers.iter().enumerate() {
            // SAFETY: private pipelines define these slots and the prepared descriptors
            // cover each allocation. Each encoder ends before dependent work is enqueued.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, slot) };
        }
        let width = pipeline
            .threadExecutionWidth()
            .min(pipeline.maxTotalThreadsPerThreadgroup());
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            size(if per_tile {
                count
            } else {
                count.div_ceil(width)
            }),
            size(width),
        );
        encoder.endEncoding();
        Ok(())
    }
}
