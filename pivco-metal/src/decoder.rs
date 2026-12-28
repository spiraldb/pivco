// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use crate::{
    MetalDevice,
    device::{Buffer, Pipeline, SHARED, allocate, size as grid, upload},
    schedule::compact_bitmaps,
};
use core::ptr::NonNull;
use objc2::{rc::autoreleasepool, runtime::ProtocolObject};
use objc2_metal::*;
use pivco::{BytesView, Error, Result, gpu::DecodePlan};

type Command = ProtocolObject<dyn MTLCommandBuffer>;
const PRIVATE: MTLResourceOptions = MTLResourceOptions::StorageModePrivate;
const GUARD: usize = 16;

impl MetalDevice {
    /// Validate framing and stage the original payload. No host borrow survives.
    pub fn prepare(&self, view: BytesView<'_>) -> Result<MetalDecoder> {
        self.prepare_batch(&[view])
    }

    /// Stage independent columns together. The output is their concatenation
    /// in input order, validated as one unit.
    pub fn prepare_batch(&self, views: &[BytesView<'_>]) -> Result<MetalDecoder> {
        self.stage(views, None)
    }

    fn stage(
        &self,
        views: &[BytesView<'_>],
        previous: Option<[Buffer; 10]>,
    ) -> Result<MetalDecoder> {
        let (mut plan, spans) = DecodePlan::batch(views)?;
        let gpu = &self.0.device;
        let body_len: usize = spans.iter().map(|s| s.len()).sum();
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
        let mut at = 0;
        for span in &spans {
            dst[at..at + span.len()].copy_from_slice(span);
            at += span.len();
        }
        let expanded = compact_bitmaps(&mut plan);
        let words = plan.words as usize;
        let mut tiles = core::mem::take(&mut plan.tiles);
        tiles.append(&mut plan.shallow_tiles);
        let buffers = [
            bodies,
            reserve(1, plan.symbols.len(), SHARED)?,
            reserve(2, size_of_val(plan.nodes.as_slice()), SHARED)?,
            reserve(3, size_of_val(plan.bitmaps.as_slice()), SHARED)?,
            reserve(4, size_of_val(tiles.as_slice()), SHARED)?,
            self.0.tables.clone(),
            reserve(6, expanded * 4 + GUARD, PRIVATE)?,
            reserve(7, words * size_of::<u16>(), PRIVATE)?,
            reserve(8, plan.len + GUARD, SHARED)?,
            reserve(9, 4, SHARED)?,
        ];
        upload(&buffers[1], &plan.symbols);
        upload(&buffers[2], &plan.nodes);
        upload(&buffers[3], &plan.bitmaps);
        upload(&buffers[4], &tiles);
        Ok(MetalDecoder {
            device: self.clone(),
            buffers,
            jobs: plan.bitmaps.len(),
            len: plan.len,
            counts: [
                plan.nodes.len() as u32,
                plan.bitmaps.len() as u32,
                tiles.len() as u32,
                body_len as u32,
                plan.symbols.len() as u32,
                plan.words,
                plan.len as u32,
                expanded as u32,
            ],
        })
    }
}

/// A resident, reusable column. Repeated decodes recompute every bitmap and rank.
pub struct MetalDecoder {
    device: MetalDevice,
    buffers: [Buffer; 10],
    jobs: usize,
    len: usize,
    counts: [u32; 8],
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
    /// decoder retains no host borrows.
    pub fn restage_batch(self, views: &[BytesView<'_>]) -> Result<Self> {
        self.device.stage(views, Some(self.buffers))
    }

    fn record(&mut self, command: &Command, repeats: u32) -> Result<()> {
        let ctx = &self.device.0;
        // SAFETY: the previous submission is complete. Shared status is sticky
        // across timing repetitions so a later success can't hide an error.
        unsafe { self.buffers[9].contents().cast::<u32>().write(0) };
        // One encoder per kernel dispatch. With shader validation on the Apple
        // Paravirtual device, `decode` dispatched after `prepare` in the same
        // encoder wrote no output and set no error.
        let dispatch = |pipeline: &Pipeline, groups: usize, threads: usize| -> Result<()> {
            let encoder = command
                .computeCommandEncoder()
                .ok_or_else(|| Error::new("Metal compute encoder unavailable"))?;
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
            encoder.setComputePipelineState(pipeline);
            encoder.dispatchThreadgroups_threadsPerThreadgroup(grid(groups), grid(threads));
            encoder.endEncoding();
            Ok(())
        };
        // One thread per bitmap, then one thread group per tile.
        let width = ctx.prepare.threadExecutionWidth();
        for _ in 0..repeats {
            if self.jobs != 0 {
                dispatch(&ctx.prepare, self.jobs.div_ceil(width), width)?;
            }
            if self.counts[2] != 0 {
                dispatch(
                    &ctx.decode,
                    self.counts[2] as usize,
                    ctx.decode.threadExecutionWidth(),
                )?;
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
            return Err(Error::new("Invalid bitmap, rank population or rANS stream"));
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
        let dst = output
            .get_mut(..self.len)
            .ok_or_else(|| Error::new("Metal output too short"))?;
        dst.copy_from_slice(self.decode_shared()?);
        Ok(())
    }

    /// Average resident GPU seconds per decode, excluding submission and readback.
    pub fn time_device(&mut self, repetitions: u32, output: &mut [u8]) -> Result<f64> {
        let dst = output
            .get_mut(..self.len)
            .ok_or_else(|| Error::new("Metal output too short"))?;
        let (bytes, elapsed) = self.run(repetitions, true)?;
        if !bytes.is_empty() && (!elapsed.is_finite() || elapsed <= 0.) {
            return Err(Error::new("Metal did not report a positive GPU duration"));
        }
        dst.copy_from_slice(bytes);
        Ok(elapsed)
    }

    fn run(&mut self, repetitions: u32, timed: bool) -> Result<(&[u8], f64)> {
        if repetitions == 0 {
            return Err(Error::new("Need positive repetitions"));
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
                return Err(Error::new("Metal overran output"));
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
            let encoded = EncodedBytes::encode(&data, opts)?;
            let mut decoder = device.prepare(encoded.as_view())?;
            assert_ne!(decoder.jobs, 0);
            let mut out = alloc::vec![0x5a; data.len()];
            decoder.time_device(1, &mut out)?;
            assert_eq!(out, data);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a Metal device"]
    fn restage_overwrites_every_byte_in_the_same_buffer() -> Result<()> {
        let device = MetalDevice::system_default()?.unwrap();
        let flags: alloc::vec::Vec<_> = (0..65541).map(|i| u8::from(i % 43 < 2)).collect();
        let flipped: alloc::vec::Vec<_> = flags.iter().map(|v| v ^ 1).collect();
        let first = EncodedBytes::encode(&flags, ByteOptions::pha())?;
        let second = EncodedBytes::encode(&flipped, ByteOptions::pha())?;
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
        let encoded = EncodedBytes::encode(&[3, 7, 3, 7], ByteOptions::ph())?;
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
