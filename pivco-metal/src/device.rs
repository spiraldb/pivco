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
                .ok_or_else(|| Error::new("Metal queue allocation failed"))?;
            let library = device
                .newLibraryWithSource_options_error(
                    &NSString::from_str(include_str!("decode.metal")),
                    None,
                )
                .map_err(|e| Error::new(format!("Metal shader compilation failed: {e}")))?;
            let prepare = pipeline(&device, &library, "prepare")?;
            let decode = pipeline(&device, &library, "decode")?;
            let simd = simd_pipelines(&device, &library);
            let tables = pivco::gpu::rans_tables();
            let tables_buffer = allocate(&device, size_of_val(tables.as_slice()), SHARED)?;
            upload(&tables_buffer, &tables);
            Ok(Some(Self(Rc::new(Context {
                device,
                queue,
                library,
                tables: tables_buffer,
                simd,
                prepare,
                decode,
            }))))
        })
    }

    /// Why this device uses the scalar decoder, if SIMD specialization failed
    /// or the pipeline lacks the required capabilities.
    pub fn simd_unavailable_reason(&self) -> Option<&str> {
        self.0.simd.as_ref().err().map(Error::message)
    }

    /// Name reported by the selected Metal device.
    pub fn name(&self) -> String {
        self.0.device.name().to_string()
    }

    /// Validate the node and tile ABI on the device.
    pub fn check_abi(&self) -> Result<()> {
        autoreleasepool(|_| {
            let pipeline = pipeline(&self.0.device, &self.0.library, "check_abi")?;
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
            let input = allocate(&self.0.device, bytes.len(), SHARED)?;
            upload(&input, &bytes);
            let output = allocate(&self.0.device, expected.len(), SHARED)?;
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
            command.commit();
            command.waitUntilCompleted();
            check_completed(&command)?;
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

fn simd_pipelines(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
) -> Result<[SimdPipelines; 2]> {
    if !cfg!(target_arch = "aarch64") {
        return Err(Error::new("SIMD decoding requires Apple silicon"));
    }
    let direct = pipeline(device, library, "decode_direct")?;
    let specialize = |paired: bool| -> Result<SimdPipelines> {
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
        let make = |name: &str| {
            let function = library
                .newFunctionWithName_constantValues_error(&NSString::from_str(name), &constants)
                .map_err(|e| Error::new(format!("Metal specialization failed for {name}: {e}")))?;
            device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| Error::new(format!("Metal pipeline creation failed for {name}: {e}")))
        };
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
        .ok_or_else(|| Error::new("Metal pipeline limits do not support 32-lane SIMD decoding"))
}
