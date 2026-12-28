// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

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

pub(crate) struct Context {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub tables: Buffer,
    pub prepare: Pipeline,
    pub decode: Pipeline,
    pub library: Retained<ProtocolObject<dyn MTLLibrary>>,
}

impl MetalDevice {
    /// Return `None` when Metal has no device. Failure to compile the library
    /// or create the queue or pipelines returns an error.
    pub fn system_default() -> Result<Option<Self>> {
        autoreleasepool(|_| {
            let Some(device) = MTLCreateSystemDefaultDevice() else {
                return Ok(None);
            };
            let queue = device
                .newCommandQueue()
                .ok_or_else(|| Error::new("Metal queue allocation failed"))?;
            let library = device
                .newLibraryWithSource_options_error(
                    &NSString::from_str(include_str!("decode.metal")),
                    None,
                )
                .map_err(|e| Error::new(format!("Metal shader compilation failed: {e}")))?;
            let prepare = pipeline(&device, &library, "prepare")?;
            let decode = pipeline(&device, &library, "decode")?;
            let tables = pivco::gpu::rans_tables();
            let tables_buffer = allocate(&device, size_of_val(tables.as_slice()), SHARED)?;
            upload(&tables_buffer, &tables);
            Ok(Some(Self(Rc::new(Context {
                device,
                queue,
                library,
                tables: tables_buffer,
                prepare,
                decode,
            }))))
        })
    }

    /// Name reported by the selected Metal device.
    pub fn name(&self) -> String {
        self.0.device.name().to_string()
    }

    /// Validate node and tile layouts on the device.
    pub fn check_abi(&self) -> Result<()> {
        use pivco::gpu::{Node, Tile};

        // Upload the same types as a decode. The shader reads each named
        // field in order, so a field swap fails even if the size is unchanged.
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Probe {
            node: Node,
            tile: Tile,
        }
        const WORDS: usize = 12;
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
        };
        autoreleasepool(|_| {
            let pipeline = pipeline(&self.0.device, &self.0.library, "check_abi")?;
            let input = allocate(&self.0.device, size_of::<Probe>(), SHARED)?;
            upload(&input, &[probe]);
            let output = allocate(&self.0.device, size_of::<Probe>(), SHARED)?;
            let command = self.0.command()?;
            let encoder = command
                .computeCommandEncoder()
                .ok_or_else(|| Error::new("Metal encoder allocation failed"))?;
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
                return Err(Error::new("Metal node/tile ABI mismatch"));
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
        return Err(Error::new("Metal buffer exceeds the device limit"));
    }
    gpu.newBufferWithLength_options(size, mode)
        .ok_or_else(|| Error::new(format!("Metal cannot allocate {size} bytes")))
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
            .ok_or_else(|| Error::new("Metal command allocation failed"))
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
        return Err(Error::new(format!(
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
        .ok_or_else(|| Error::new(format!("Metal function missing: {name}")))?;
    device
        .newComputePipelineStateWithFunction_error(&function)
        .map_err(|e| Error::new(format!("Metal pipeline creation failed: {e}")))
}
