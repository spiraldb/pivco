// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

#![cfg(feature = "cost")]

use pivco::{EncodedBytes, Result, advanced::ByteOptions};
use pivco_cuda::{CudaDecoder, Kernel};

#[test]
fn terminal_entropy_fusion_removes_rank_traffic() -> Result<()> {
    let input: Vec<u8> = (0..32768)
        .map(|i| if i % 17 == 0 { 255 } else { 0 })
        .collect();
    let encoded = EncodedBytes::encode_with_options(&input, ByteOptions::pha())?;
    let mut gpu = CudaDecoder::new(encoded.as_view())?;
    let general = gpu.work(Kernel::General);
    let fused = gpu.work(Kernel::Specialized);
    assert!(
        general.entropy_bytes > 0,
        "fixture must exercise entropy-coded leaf pair"
    );
    assert_eq!(general.entropy_bytes, fused.entropy_bytes);
    assert_eq!(general.launches, 3); // reset, prepare/ranks, traversal
    assert_eq!(fused.launches, 2); // reset, fused entropy expansion
    assert!(general.scan_values > 0);
    assert_eq!(fused.scan_values, 0);
    assert!(fused.read_bytes < general.read_bytes && fused.write_bytes < general.write_bytes);
    let mut output = vec![0; input.len()];
    for kernel in [Kernel::General, Kernel::Specialized] {
        gpu.decode_into(&mut output, kernel)?;
        assert_eq!(output, input);
    }
    Ok(())
}

#[test]
fn raw_native_layout_accounts_for_the_executed_fallback() -> Result<()> {
    let input: Vec<u8> = (0..65539usize)
        .map(|i| ((i * 173 + i / 256) & 255) as u8)
        .collect();
    let encoded = EncodedBytes::encode_with_options(&input, ByteOptions::ph())?;
    assert!(encoded.as_view().block_is_raw(0));
    let mut gpu = CudaDecoder::new(encoded.as_view())?;
    assert_eq!(gpu.work(Kernel::General), gpu.work(Kernel::Specialized));
    assert_eq!(
        gpu.work(Kernel::Specialized).copy_values,
        input.len() as u64
    );
    let mut output = vec![0; input.len()];
    gpu.decode_into(&mut output, Kernel::Specialized)?;
    assert_eq!(output, input);
    Ok(())
}

#[path = "../../gpu-support/tests/cpu_reference.rs"]
mod cpu_reference;

#[test]
fn cost_counts_resolved_depth_and_vertical_tails() -> Result<()> {
    // The unused first literal collapses away. The remaining four bitmaps
    // see populations of 5, 4, 3 and 2 per repetition, ending in a leaf pair.
    let tree = pivco::PivcoTree::from_bytes(&[1, 0, 42, 1, 0, 0, 1, 0, 1, 1, 0, 2, 1, 0, 3, 0, 4])?;
    let data = [0, 1, 2, 3, 4].repeat(1000);
    let encoded = cpu_reference::encode(&data, tree, ByteOptions::pha())?;
    let gpu = CudaDecoder::new(encoded.as_view())?;
    let work = gpu.work(Kernel::Specialized);
    assert_eq!(work.merge_values, 12_000);
    assert_eq!(work.third_level_values, 5000);
    assert_eq!(work.deeper_values, 2000);
    assert_eq!(work.copy_values, 0);

    let tree = pivco::PivcoTree::from_bytes(&[0x13, 0, 1, 2, 3, 4, 5, 6, 7])?;
    let encoded = cpu_reference::encode(&data, tree, ByteOptions::ph())?;
    let gpu = CudaDecoder::new(encoded.as_view())?;
    let work = gpu.work(Kernel::Specialized);
    assert_eq!(work.vertical_values, 5000);
    assert_eq!(work.lookup_values, 5000);
    assert_eq!(work.merge_values, 0);
    Ok(())
}
