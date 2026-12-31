// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use crate::schedule::WIDTHS;
use alloc::{
    format,
    rc::Rc,
    string::{String, ToString},
};
use core::slice;
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::*;
use pivco::{Error, Result};

// Metal's default device discovery requires CoreGraphics on macOS.
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

pub(crate) type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
pub(crate) type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
pub(crate) type Command = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

/// Reusable device, command queue and compiled shader library.
/// Clone to share the cache across prepared columns on the same host thread.
#[derive(Clone)]
pub struct MetalDevice(pub(crate) Rc<Context>);

type SimdPipelines = (Pipeline, [Pipeline; 6]);

pub(crate) struct Context {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub tables: Buffer,
    pub simd_planning: bool,
    pub planner: Result<Pipeline>,
    pub serial_planner: Result<Pipeline>,
    pub schedule: Result<Pipeline>,
    pub planned_walk: Result<Pipeline>,
    pub plan_prepare: Result<Pipeline>,
    pub prepare: Pipeline,
    pub decode: Pipeline,
    pub simd: Result<[SimdPipelines; 2]>,
    pub library: Retained<ProtocolObject<dyn MTLLibrary>>,
}

impl MetalDevice {
    /// Return `None` when Metal has no device. Failure to compile the library
    /// or create the queue or scalar pipelines returns an error. If only SIMD
    /// specialization fails, the scalar pipelines remain available.
    pub fn system_default() -> Result<Option<Self>> {
        autoreleasepool(|_| {
            let Some(device) = MTLCreateSystemDefaultDevice() else {
                return Ok(None);
            };
            let queue = device
                .newCommandQueue()
                .ok_or_else(|| Error::Backend("Metal queue allocation failed".into()))?;
            let library = device
                .newLibraryWithSource_options_error(
                    &NSString::from_str(concat!(
                        "#define PIVCO_EMBEDDED 1\n",
                        include_str!("decode.metal"),
                        "\n",
                        include_str!("../../gpu-support/plan.h")
                    )),
                    None,
                )
                .map_err(|e| Error::Backend(format!("Metal shader compilation failed: {e}")))?;
            let serial_planner = pipeline(&device, &library, "plan_serial");
            let planner = pipeline(&device, &library, "plan_blocks");
            let prepare = pipeline(&device, &library, "prepare")?;
            let decode = pipeline(&device, &library, "decode")?;
            let simd = simd_pipelines(&device, &library);
            // With shader validation the Apple Paravirtual GPU can complete
            // a grouped plan and decode with untouched output and no error.
            // Use separate GPU passes there. Host-planned SIMD still works.
            let simd_planning = simd.is_ok() && !device.name().to_string().contains("Paravirtual");
            let plan_prepare = specialized_pipeline(&device, &library, "plan_prepare", false);
            let schedule = pipeline(&device, &library, "schedule_blocks");
            let planned_walk = specialized_pipeline(&device, &library, "decode_planned", false);
            let tables = pivco::gpu::rans_tables();
            let tables_buffer = allocate(&device, size_of_val(tables.as_slice()), SHARED)?;
            upload(&tables_buffer, &tables);
            Ok(Some(Self(Rc::new(Context {
                device,
                queue,
                library,
                tables: tables_buffer,
                simd,
                simd_planning,
                planner,
                serial_planner,
                schedule,
                planned_walk,
                plan_prepare,
                prepare,
                decode,
            }))))
        })
    }

    /// Why this device uses the scalar decoder, if SIMD specialization failed
    /// or the pipeline lacks the required capabilities.
    pub fn simd_unavailable_reason(&self) -> Option<String> {
        self.0.simd.as_ref().err().map(ToString::to_string)
    }

    /// Name reported by the selected Metal device.
    pub fn name(&self) -> String {
        self.0.device.name().to_string()
    }

    /// Validate node, tile and shallow merge layouts on the device.
    pub fn check_abi(&self) -> Result<()> {
        use crate::schedule::Merge;
        use pivco::gpu::{Node, Tile};

        // Upload the same types as a decode. The shader reads each named
        // field in order, so a field swap fails even if the size is unchanged.
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Probe {
            node: Node,
            tile: Tile,
            merge: Merge,
        }
        const WORDS: usize = 36;
        const _: () = assert!(size_of::<Probe>() == WORDS * size_of::<u32>());
        let probe = Probe {
            node: Node {
                kind: 1,
                n: 2,
                src: 3,
                aux: 4,
                left: 5,
                right: 6,
                rank: 7,
                expected_right: 8,
            },
            tile: Tile {
                root: 9,
                pos: 10,
                out: 11,
                n: 12,
            },
            merge: Merge {
                root: [13, 14, 15, 16],
                branches: [[17, 18], [19, 20]],
                ends: [
                    [21, 22, 23, 24],
                    [25, 26, 27, 28],
                    [29, 30, 31, 32],
                    [33, 34, 35, 36],
                ],
            },
        };
        autoreleasepool(|_| {
            let pipeline = pipeline(&self.0.device, &self.0.library, "check_abi")?;
            let input = allocate(&self.0.device, size_of::<Probe>(), SHARED)?;
            upload(&input, &[probe]);
            let output = allocate(&self.0.device, size_of::<Probe>(), SHARED)?;
            let command = self.0.command()?;
            let encoder = command
                .computeCommandEncoder()
                .ok_or_else(|| Error::Backend("Metal encoder allocation failed".into()))?;
            encoder.setComputePipelineState(&pipeline);
            // SAFETY: the shader reads one Probe and writes WORDS initialized u32s.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(&input), 0, 0);
                encoder.setBuffer_offset_atIndex(Some(&output), 0, 1);
            }
            encoder.dispatchThreadgroups_threadsPerThreadgroup(size(1), size(1));
            encoder.endEncoding();
            command.commit();
            command.waitUntilCompleted();
            check_completed(&command)?;
            // SAFETY: dispatch has completed, initialized all bytes and no writer can access output.
            let decoded =
                unsafe { slice::from_raw_parts(output.contents().cast::<u32>().as_ptr(), WORDS) };
            if !decoded.iter().copied().eq(1..=WORDS as u32) {
                return Err(Error::Backend("Metal node/tile/merge ABI mismatch".into()));
            }
            Ok(())
        })
    }
}

pub(crate) const SHARED: MTLResourceOptions = MTLResourceOptions::StorageModeShared;

pub(crate) fn allocate(
    gpu: &ProtocolObject<dyn MTLDevice>,
    bytes: usize,
    mode: MTLResourceOptions,
) -> Result<Buffer> {
    // Metal requires a valid binding even for arrays no thread will index.
    let size = bytes.max(16);
    if size > gpu.maxBufferLength() {
        return Err(Error::LimitExceeded(
            "Metal buffer exceeds the device limit".into(),
        ));
    }
    gpu.newBufferWithLength_options(size, mode)
        .ok_or_else(|| Error::Backend(format!("Metal cannot allocate {size} bytes")))
}

pub(crate) fn upload<T: Copy>(buffer: &Buffer, data: &[T]) {
    assert!(buffer.length() >= size_of_val(data));
    // SAFETY: the caller owns the aligned shared allocation. No GPU work or
    // CPU borrows from an earlier decode survive when the buffers are reused.
    unsafe {
        data.as_ptr()
            .copy_to_nonoverlapping(buffer.contents().cast::<T>().as_ptr(), data.len())
    };
}

impl Context {
    pub fn command(&self) -> Result<Command> {
        self.queue
            .commandBuffer()
            .ok_or_else(|| Error::Backend("Metal command allocation failed".into()))
    }
}

pub(crate) fn size(width: usize) -> MTLSize {
    MTLSize {
        width,
        height: 1,
        depth: 1,
    }
}

pub(crate) fn check_completed(command: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<()> {
    if command.status() != MTLCommandBufferStatus::Completed {
        return Err(Error::Backend(format!(
            "Metal command failed: {:?}",
            command.error()
        )));
    }
    Ok(())
}

fn pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    name: &str,
) -> Result<Pipeline> {
    let function = library
        .newFunctionWithName(&NSString::from_str(name))
        .ok_or_else(|| Error::Backend(format!("Metal function missing: {name}")))?;
    device
        .newComputePipelineStateWithFunction_error(&function)
        .map_err(|e| Error::Backend(format!("Metal pipeline creation failed: {e}")))
}

fn simd_pipelines(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
) -> Result<[SimdPipelines; 2]> {
    if !cfg!(target_arch = "aarch64") {
        return Err(Error::Backend(
            "SIMD decoding requires Apple silicon".into(),
        ));
    }
    let direct = pipeline(device, library, "decode_direct")?;
    let specialize = |paired: bool| -> Result<SimdPipelines> {
        let make = |name| specialized_pipeline(device, library, name, paired);
        Ok((
            make("prepare_simd")?,
            [
                direct.clone(),
                make("decode_two")?,
                make("decode_three")?,
                make("decode_simd")?,
                make("decode_windows")?,
                make("decode_packed")?,
            ],
        ))
    };
    let variants = [specialize(false)?, specialize(true)?];
    let fits = |p: &Pipeline, threads| {
        p.threadExecutionWidth() == 32
            && p.maxTotalThreadsPerThreadgroup() >= threads
            && p.staticThreadgroupMemoryLength() <= device.maxThreadgroupMemoryLength()
    };
    variants
        .iter()
        .all(|(prep, walk)| fits(prep, 32) && walk.iter().zip(WIDTHS).all(|(p, w)| fits(p, w)))
        .then_some(variants)
        .ok_or_else(|| {
            Error::Backend("Metal pipeline limits do not support 32-lane SIMD decoding".into())
        })
}

fn specialized_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    name: &str,
    paired: bool,
) -> Result<Pipeline> {
    let constants = MTLFunctionConstantValues::new();
    // SAFETY: constant 0 is a Metal bool. Metal copies this byte
    // while the local value is still alive.
    unsafe {
        constants.setConstantValue_type_atIndex(
            core::ptr::NonNull::from(&paired).cast(),
            MTLDataType::Bool,
            0,
        );
    }
    let function = library
        .newFunctionWithName_constantValues_error(&NSString::from_str(name), &constants)
        .map_err(|e| Error::Backend(format!("Metal specialization failed for {name}: {e}")))?;
    device
        .newComputePipelineStateWithFunction_error(&function)
        .map_err(|e| Error::Backend(format!("Metal pipeline creation failed for {name}: {e}")))
}
