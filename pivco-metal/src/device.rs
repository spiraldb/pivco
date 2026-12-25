// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use alloc::{
    format,
    rc::Rc,
    string::{String, ToString},
};
use core::{ptr, slice};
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
    /// Return None when Metal has no device. Shader or queue failures return an error.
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
            let tables = pivco::gpu::rans_tables()
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<alloc::vec::Vec<_>>();
            let tables_buffer = device
                .newBufferWithLength_options(tables.len(), MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| Error::new("Metal table allocation failed"))?;
            // SAFETY: the fresh shared allocation covers the table and is not in flight.
            unsafe {
                ptr::copy_nonoverlapping(
                    tables.as_ptr(),
                    tables_buffer.contents().cast::<u8>().as_ptr(),
                    tables.len(),
                )
            };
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

    pub fn name(&self) -> String {
        self.0.device.name().to_string()
    }

    /// Validate the node and tile ABI on the device.
    pub fn check_abi(&self) -> Result<()> {
        autoreleasepool(|_| {
            let pipeline = self.0.pipeline("check_abi")?;
            use core::mem::{offset_of, size_of};
            use pivco::gpu::{Node, Tile};
            const {
                assert!(size_of::<Node>() == 32 && size_of::<Tile>() == 16);
            }
            let node = Node {
                kind: 0x10203040,
                n: 0x10203041,
                src: 0x10203042,
                aux: 0x10203043,
                left: 0x10203044,
                right: 0x10203045,
                rank: 0x10203046,
                expected_right: 0x10203047,
            };
            let tile = Tile {
                root: 0x10203048,
                pos: 0x10203049,
                out: 0x1020304a,
                n: 0x1020304b,
            };
            let fields: [(usize, u32); 12] = [
                (offset_of!(Node, kind), node.kind),
                (offset_of!(Node, n), node.n),
                (offset_of!(Node, src), node.src),
                (offset_of!(Node, aux), node.aux),
                (offset_of!(Node, left), node.left),
                (offset_of!(Node, right), node.right),
                (offset_of!(Node, rank), node.rank),
                (offset_of!(Node, expected_right), node.expected_right),
                (32 + offset_of!(Tile, root), tile.root),
                (32 + offset_of!(Tile, pos), tile.pos),
                (32 + offset_of!(Tile, out), tile.out),
                (32 + offset_of!(Tile, n), tile.n),
            ];
            let mut bytes = [0u8; 48];
            let mut expected = [0u8; 48];
            for (i, (offset, value)) in fields.into_iter().enumerate() {
                bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
                expected[4 * i..4 * i + 4].copy_from_slice(&value.to_le_bytes());
            }
            let input = self.0.upload(&bytes)?;
            let output = self.0.buffer(48)?;
            let command = self.0.command()?;
            let encoder = command
                .computeCommandEncoder()
                .ok_or_else(|| Error::new("Metal encoder allocation failed"))?;
            encoder.setComputePipelineState(&pipeline);
            // SAFETY: the shader reads one 48-byte ABI fixture and writes 48 initialized bytes.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(&input), 0, 0);
                encoder.setBuffer_offset_atIndex(Some(&output), 0, 1);
            }
            encoder.dispatchThreadgroups_threadsPerThreadgroup(size(1), size(1));
            encoder.endEncoding();
            finish(&command)?;
            // SAFETY: dispatch has completed, initialized all bytes and no writer can access output.
            let decoded =
                unsafe { slice::from_raw_parts(output.contents().cast::<u8>().as_ptr(), 48) };
            if decoded != expected {
                return Err(Error::new("Metal node/tile ABI mismatch"));
            }
            Ok(())
        })
    }
}

impl Context {
    pub fn pipeline(&self, name: &str) -> Result<Pipeline> {
        pipeline(&self.device, &self.library, name)
    }

    pub fn buffer(&self, bytes: usize) -> Result<Buffer> {
        if bytes.max(4) > self.device.maxBufferLength() {
            return Err(Error::new("Metal buffer exceeds device limit"));
        }
        self.device
            .newBufferWithLength_options(bytes.max(4), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Error::new("Metal buffer allocation failed"))
    }

    pub fn upload(&self, bytes: &[u8]) -> Result<Buffer> {
        let buffer = self.buffer(bytes.len())?;
        // SAFETY: shared allocation covers the input, is CPU-accessible, and has not been submitted.
        unsafe {
            ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                buffer.contents().cast::<u8>().as_ptr(),
                bytes.len(),
            )
        };
        Ok(buffer)
    }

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

pub(crate) fn finish(command: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<()> {
    command.commit();
    command.waitUntilCompleted();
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
