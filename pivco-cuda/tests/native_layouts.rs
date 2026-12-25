// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#![cfg(feature = "cuda")]
use pivco::{ByteOptions, BytesView, PivcoTree, Result, gpu::DecodePlan};
use pivco_cuda::{CudaDecoder, Kernel};

fn verify(view: BytesView<'_>, expected: &[u8]) -> Result<()> {
    assert_eq!(view.decode()?, expected);
    let mut decoder = CudaDecoder::new(view)?;
    for kernel in [Kernel::General, Kernel::Specialized] {
        let mut output = vec![0xa5; expected.len() + 17];
        decoder.decode_into(&mut output, kernel)?;
        assert_eq!(&output[..expected.len()], expected);
        assert_eq!(&output[expected.len()..], &[0xa5; 17]);
        output.fill(0xa5);
        decoder.time_device_graph(kernel, 2, &mut output)?;
        assert_eq!(&output[..expected.len()], expected);
        assert_eq!(&output[expected.len()..], &[0xa5; 17]);
    }
    Ok(())
}

#[path = "support/cpu_reference.rs"]
mod cpu_reference;

#[test]
fn grouped_rans_table_boundaries_and_partial_block() -> Result<()> {
    // The root has one leaf and one flat child, so every bitmap goes through
    // rank preparation. Interleave tables and end with a partial warp group.
    let tree = PivcoTree::from_bytes(&[1, 0, 13, 2, 25, 54, 97, 210])?;
    let block = 4096;
    let input: Vec<u8> = (0..2051 * block)
        .map(|i| {
            let stride = [5, 9, 17, 2][(i / block) % 4];
            if i % stride == 0 {
                [25, 54, 97, 210][(i / stride) % 4]
            } else {
                13
            }
        })
        .collect();
    let encoded = cpu_reference::encode(&input, tree, ByteOptions::pha().with_block_size(block))?;
    let plan = DecodePlan::new(encoded.as_view())?;
    assert_eq!(plan.bitmaps.len(), 2051);
    let mut tables = 0u32;
    let mut last = 0;
    for &job in &plan.bitmaps {
        let node = plan.nodes[job as usize];
        if (32..64).contains(&node.kind) {
            tables |= 1 << (node.kind & 15);
            last = node.src as usize;
        }
    }
    assert!(tables.count_ones() >= 2);
    verify(encoded.as_view(), &input)?;
    let mut wire = encoded.to_bytes()?;
    let start = wire.len() - encoded.headers().len() - encoded.bodies().len() + last;
    wire[start..start + 4].fill(0);
    let bad = pivco::EncodedBytes::from_bytes(&wire)?;
    assert!(bad.decode().is_err());
    let mut gpu = CudaDecoder::new(bad.as_view())?;
    let mut output = vec![0xa5; input.len()];
    assert!(gpu.decode_into(&mut output, Kernel::Specialized).is_err());
    assert!(output.iter().all(|&b| b == 0xa5));
    Ok(())
}
