// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#![cfg(feature = "cuda")]

use pivco::{ByteOptions, EncodedBytes, PivcoTree, Result};
use pivco_cuda::{CudaBatch, CudaDecoder, Kernel};

#[test]
fn graph_joins_each_column_and_reuses_decoders() -> Result<()> {
    let input: Vec<Vec<u8>> = [2, 3, 5, 17, 256]
        .into_iter()
        .map(|k| {
            (0..(32768 * 5 + k))
                .map(|i| ((i * 31 + i / 7) % k) as u8)
                .collect()
        })
        .collect();
    let mut decoders = input
        .iter()
        .map(|data| {
            let encoded = EncodedBytes::encode(data, ByteOptions::pha().with_block_size(32768))?;
            CudaDecoder::new(encoded.as_view())
        })
        .collect::<Result<Vec<_>>>()?;
    assert!(CudaBatch::new(&mut decoders, 0).is_err());
    assert!(CudaBatch::new(&mut decoders, 6).is_err());
    for streams in [1, 2, 4, 5] {
        let mut graph = CudaBatch::new(&mut decoders, streams)?;
        let mut storage: Vec<_> = input.iter().map(|v| vec![0xa5; v.len() + 7]).collect();
        let mut outputs: Vec<_> = storage.iter_mut().map(Vec::as_mut_slice).collect();
        assert!(graph.decode_into(&mut outputs[..4]).is_err());
        assert!(graph.time_device_graph(0, &mut outputs).is_err());
        graph.decode_into(&mut outputs)?;
        for (data, out) in input.iter().zip(outputs.iter_mut()) {
            assert_eq!(&out[..data.len()], data);
            out[..data.len()].fill(0);
        }
        assert!(graph.time_device_graph(3, &mut outputs)? > 0.);
        for (data, out) in input.iter().zip(outputs.iter()) {
            assert_eq!(&out[..data.len()], data);
            assert_eq!(out[data.len()..], [0xa5; 7]);
        }
        outputs[3] = &mut [];
        assert!(graph.decode_into(&mut outputs).is_err());
    }
    let mut out = vec![0; input[0].len()];
    decoders[0].decode_into(&mut out, Kernel::Specialized)?;
    assert_eq!(out, input[0]);
    Ok(())
}

#[test]
fn odd_final_group_writes_only_logical_bytes() -> Result<()> {
    let block = 32768;
    let options = ByteOptions::pha().with_block_size(block);
    let input: Vec<u8> = (0..block * 257 + 16387)
        .map(|i| if i % 7 == 0 { 0 } else { 1 + (i % 4) as u8 })
        .collect();
    let tree = pivco::PivcoTree::from_bytes(&[1, 0, 0, 2, 1, 2, 3, 4])?;
    let encoded = EncodedBytes::encode_with_tree(&input, tree, options)?;
    let mut decoder = CudaDecoder::new(encoded.as_view())?;
    let mut out = vec![0xa5; input.len() + 8];
    decoder.decode_into(&mut out, Kernel::Specialized)?;
    assert_eq!(out[..input.len()], input);
    assert_eq!(out[input.len()..], [0xa5; 8]);
    Ok(())
}

#[test]
fn direct_roots_share_capture_with_independent_native_outputs() -> Result<()> {
    let block = 32768usize;
    // Alternate fill, sparse exceptions, moderately skewed, and raw bits.
    let data: Vec<_> = (0..block * 32 + 777)
        .map(|i| {
            let v = (i as u32).wrapping_mul(0x9e3779b1).rotate_left(7);
            match (i / block) % 4 {
                0 => 0,
                1 => u8::from(i.is_multiple_of(512)),
                2 => u8::from(v % 8 == 1),
                _ => u8::from(v.is_multiple_of(2)),
            }
        })
        .collect();
    let e = EncodedBytes::encode_with_tree(
        &data,
        PivcoTree::from_bytes(&[1, 0, 0, 0, 1])?,
        ByteOptions::pha().with_block_size(block),
    )?;
    let plan = pivco::gpu::DecodePlan::new(e.as_view())?;
    assert!(plan.nodes.iter().any(|n| (32..64).contains(&n.kind)));
    assert!(plan.nodes.iter().any(|n| matches!(n.kind, 17 | 18)));
    assert!(plan.nodes.iter().any(|n| n.kind == 16));
    let mut decoders = (0..3)
        .map(|_| CudaDecoder::new(e.as_view()))
        .collect::<Result<Vec<_>>>()?;
    for streams in [1, 3, 2, 1] {
        let mut batch = CudaBatch::new(&mut decoders, streams)?;
        let mut storage = vec![vec![0xa5; data.len() + 17]; 3];
        let mut output: Vec<_> = storage.iter_mut().map(Vec::as_mut_slice).collect();
        batch.decode_into(&mut output)?;
        for v in &mut output {
            assert_eq!(&v[..data.len()], data);
            v.fill(0xa5);
        }
        assert!(batch.time_device_graph(4, &mut output)? > 0.);
        for v in &output {
            assert_eq!(&v[..data.len()], data);
            assert_eq!(v[data.len()..], [0xa5; 17]);
        }
    }
    let mut output = vec![0xa5; data.len()];
    decoders[0].decode_into(&mut output, Kernel::Specialized)?;
    assert_eq!(output, data);
    Ok(())
}
