// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

#![cfg(feature = "cost")]

use pivco::{ByteOptions, EncodedBytes, Result};
use pivco_cuda::{CudaDecoder, Kernel};

#[test]
fn terminal_entropy_fusion_removes_rank_traffic() -> Result<()> {
    let input: Vec<u8> = (0..32768)
        .map(|i| if i % 17 == 0 { 255 } else { 0 })
        .collect();
    let encoded = EncodedBytes::encode(&input, ByteOptions::pha())?;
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
    let encoded = EncodedBytes::encode(&input, ByteOptions::ph())?;
    assert!(encoded.as_view().block_is_raw(0));
    let mut gpu = CudaDecoder::new(encoded.as_view())?;
    assert_eq!(gpu.work(Kernel::General), gpu.work(Kernel::Specialized));
    let mut output = vec![0; input.len()];
    gpu.decode_into(&mut output, Kernel::Specialized)?;
    assert_eq!(output, input);
    Ok(())
}
