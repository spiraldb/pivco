// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

#![cfg(feature = "cuda")]
use pivco::{
    BytesView, EncodedBytes, PivcoTree, Result, advanced::ByteOptions, advanced::JointEffort,
};
use pivco_cuda::{CudaDecoder, Kernel};

#[path = "../../gpu-support/tests/cpu_reference.rs"]
mod cpu_reference;
#[path = "../../gpu-support/tests/fixtures.rs"]
mod fixtures;
#[path = "../../gpu-support/tests/golden.rs"]
mod golden;
#[path = "../../gpu-support/tests/rans.rs"]
mod rans;

const KERNELS: &[Kernel] = &[Kernel::General, Kernel::Specialized];

fn check(input: &[u8], opts: ByteOptions) {
    let encoded = EncodedBytes::encode_with_options(input, opts).unwrap();
    assert_eq!(encoded.as_view().decode().unwrap(), input);
    workspace::device_verify(&mut Workspace::new().unwrap(), &[encoded.as_view()], input).unwrap();
    let mut decoder = CudaDecoder::new(encoded.as_view()).unwrap();
    for &kernel in KERNELS {
        let mut output = vec![0xa5; input.len() + 19];
        decoder.decode_into(&mut output, kernel).unwrap();
        assert_eq!(&output[..input.len()], input, "{kernel:?}, {opts:?}");
        assert_eq!(&output[input.len()..], &[0xa5; 19]);
        output.fill(0xa5);
        let ms = decoder.time_device_graph(kernel, 2, &mut output).unwrap();
        assert!(ms.is_finite() && ms >= 0.0);
        assert_eq!(&output[..input.len()], input, "timed {kernel:?}, {opts:?}");
        assert_eq!(&output[input.len()..], &[0xa5; 19]);
    }
    if !input.is_empty() {
        assert!(
            decoder
                .decode_into(&mut vec![0; input.len() - 1], Kernel::General)
                .is_err()
        );
    }

    assert!(
        decoder
            .time_device_graph(Kernel::General, 0, &mut [])
            .is_err()
    );
}

#[test]
fn all_modes_tails_depths_and_segments() {
    let mut state = 0x123456789abcdefu64;
    let mixed: Vec<u8> = (0..270_013)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            if i < 131_072 {
                if state & 15 != 0 {
                    0
                } else {
                    (state >> 32) as u8
                }
            } else {
                (state >> 32) as u8
            }
        })
        .collect();
    for opts in [
        ByteOptions::ph(),
        ByteOptions::pha(),
        ByteOptions::op_ph(),
        ByteOptions::op_pha(),
        ByteOptions::pha().with_joint_effort(JointEffort::Auto),
        ByteOptions::pha().with_joint_effort(JointEffort::Exact),
    ] {
        for n in [
            0,
            1,
            7,
            31,
            32,
            33,
            255,
            256,
            257,
            2049,
            32767,
            32768,
            32769,
            mixed.len(),
        ] {
            check(&mixed[..n], opts);
        }
    }
    for tail in [1, 7, 31, 33, 257, 4096] {
        check(
            &mixed[..pivco::BYTE_BLOCK_SIZE + tail],
            ByteOptions::op_pha(),
        );
    }
    for depth in 1..=8 {
        let data: Vec<u8> = (0..65539).map(|i| (i % (1 << depth)) as u8).collect();
        for flat in [false, true] {
            check(&data, ByteOptions::ph().with_allow_flat(flat));
        }
    }
    check(&vec![173; 65537], ByteOptions::pha());
    // Force the format's maximum depth while keeping every branch active in the data.
    let tree = fixtures::deep_tree();
    let input: Vec<u8> = (0..131077).map(|i| (i % 40) as u8).collect();
    let encoded = cpu_reference::encode(&input, tree, ByteOptions::pha()).unwrap();
    assert_eq!(encoded.as_view().decode().unwrap(), input);
    workspace::device_verify(&mut Workspace::new().unwrap(), &[encoded.as_view()], &input).unwrap();
    let mut decoder = CudaDecoder::new(encoded.as_view()).unwrap();
    for &kernel in KERNELS {
        let mut output = vec![0xa5; input.len()];
        decoder.time_device_graph(kernel, 2, &mut output).unwrap();
        assert_eq!(output, input);
    }
}

#[test]
fn sparse_and_rans_both_polarities_and_corruption() -> Result<()> {
    for stride in [3, 7, 20, 100, 1000] {
        for invert in [false, true] {
            let input: Vec<u8> = (0..32763)
                .map(|i| u8::from((i % stride == 1) ^ invert))
                .collect();
            check(&input, ByteOptions::op_pha());
        }
    }
    fixtures::corrupt_bitmaps(|good, bad, expected| {
        verify(good, expected)?;
        reject(bad)
    })
}

fn verify(view: BytesView<'_>, expected: &[u8]) -> Result<()> {
    assert_eq!(view.decode()?, expected);
    workspace::device_verify(&mut Workspace::new()?, &[view], expected)?;
    let mut decoder = CudaDecoder::new(view)?;
    for &kernel in KERNELS {
        let mut output = vec![0xa5; expected.len()];
        decoder.decode_into(&mut output, kernel)?;
        assert_eq!(output, expected, "{kernel:?}");
    }
    Ok(())
}

fn reject(view: BytesView<'_>) -> Result<()> {
    assert!(view.decode().is_err());
    workspace::device_reject(&mut Workspace::new()?, &[view]);
    let mut decoder = CudaDecoder::new(view)?;
    for &kernel in KERNELS {
        let mut output = vec![0xa5; view.len()];
        assert!(decoder.decode_into(&mut output, kernel).is_err());
        assert!(output.iter().all(|&b| b == 0xa5));
        assert!(decoder.time_device_graph(kernel, 2, &mut output).is_err());
        assert!(output.iter().all(|&b| b == 0xa5));
    }
    Ok(())
}

#[test]
fn malformed_sparse_indices_states_and_population() -> Result<()> {
    fixtures::malformed_sparse_indices_states_and_population(verify, reject)
}

#[test]
fn rans_requires_exact_word_consumption_and_terminal_states() -> Result<()> {
    rans::exact_word_consumption_and_terminal_states(verify, reject)
}

#[test]
fn every_rans_table_flip_and_partial_stripe() {
    rans::every_table(|view, expected, table, flip| {
        let n = view.len();
        workspace::device_verify(&mut Workspace::new().unwrap(), &[view], expected).unwrap();
        let mut decoder = CudaDecoder::new(view).unwrap();
        for &kernel in KERNELS {
            let mut out = vec![0; n];
            decoder.decode_into(&mut out, kernel).unwrap();
            assert_eq!(out, expected, "table={table}, flip={flip}, n={n}");
        }
    });
}

#[test]
fn golden_streams_match_cpu() -> Result<()> {
    golden::streams(|view, expected, path| {
        eprintln!("golden stream {}", path.display());
        verify(view, expected)
    })
}

#[test]
fn packed_small_alphabets_exhaust_four_symbol_codes() {
    // Every packed selector combination, including high-bit symbol values. A raw
    // parent also exercises eight-symbol windows at arbitrary bit positions.
    for depth in 2..=4u8 {
        let symbols: Vec<u8> = (0..1u32 << depth)
            .map(|rank| (rank as u8).wrapping_mul(197).wrapping_add(83))
            .collect();
        let mut flat = vec![depth];
        flat.extend_from_slice(&symbols);
        let input: Vec<u8> = (0..1u32 << (4 * depth))
            .flat_map(|codes| {
                (0..4).map({
                    let symbols = &symbols;
                    move |i| symbols[((codes >> (i * depth)) & ((1 << depth) - 1)) as usize]
                })
            })
            .collect();
        for raw_parent in [false, true] {
            let (tree, data) = if raw_parent {
                let mut wire = vec![1, 0, 251];
                wire.extend_from_slice(&flat);
                let mut data = Vec::new();
                for chunk in input.chunks(11) {
                    data.push(251);
                    data.extend_from_slice(chunk);
                }
                (PivcoTree::from_bytes(&wire).unwrap(), data)
            } else {
                (PivcoTree::from_bytes(&flat).unwrap(), input.clone())
            };
            let encoded = cpu_reference::encode(&data, tree.clone(), ByteOptions::ph()).unwrap();
            assert_eq!(encoded.as_view().decode().unwrap(), data);
            workspace::device_verify(&mut Workspace::new().unwrap(), &[encoded.as_view()], &data)
                .unwrap();
            let mut decoder = CudaDecoder::new(encoded.as_view()).unwrap();
            for kernel in [Kernel::General, Kernel::Specialized] {
                let mut output = vec![0xa5; data.len() + 19];
                decoder.decode_into(&mut output, kernel).unwrap();
                assert_eq!(&output[..data.len()], data);
                assert_eq!(&output[data.len()..], &[0xa5; 19]);
            }
        }
    }
}

#[test]
fn raw_pairs_exhaust_nibbles_and_short_windows() {
    let mut input = Vec::new();
    for byte in 0..=255 {
        for bit in 0..8 {
            input.push(if byte & (1 << bit) != 0 { 231 } else { 47 });
        }
    }
    for tail in 0..16 {
        check(&input[..input.len() - tail], ByteOptions::ph());
    }
}

#[test]
fn mixed_binary_entropy_blocks_and_unaligned_tail() {
    let block = pivco::BYTE_BLOCK_SIZE;
    let input: Vec<u8> = (0..block * 4 + 23)
        .map(|i| {
            let stride = [2, 17, 1024, 1, 3][i / block];
            if i % stride == 0 { 249 } else { 17 }
        })
        .collect();
    let opts = ByteOptions::pha().with_segment_blocks(0);
    let encoded = EncodedBytes::encode_with_options(&input, opts).unwrap();
    let plan = pivco::gpu::DecodePlan::new(encoded.as_view()).unwrap();
    assert!(plan.nodes.iter().any(|n| (17..=18).contains(&n.kind)));
    assert!(plan.nodes.iter().any(|n| (32..64).contains(&n.kind)));
    check(&input, opts);
}

#[test]
fn rans_refill_rejects_missing_words_at_the_end_of_the_wire() -> Result<()> {
    rans::truncated_refills(reject)
}

#[test]
fn gpu_parses_block_framing() -> Result<()> {
    let mut workspace = Workspace::new()?;
    workspace::device_framing(&mut workspace)?;
    workspace::parallel_plans(&mut workspace)
}

use pivco_cuda::CudaWorkspace as Workspace;
#[path = "../../gpu-support/tests/workspace.rs"]
mod workspace;

#[test]
fn shared_workspace() -> Result<()> {
    workspace::check(&mut Workspace::new()?)?;
    workspace::overlap(Workspace::new()?, Workspace::new()?)
}
