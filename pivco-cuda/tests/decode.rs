// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

#![cfg(feature = "cuda")]
use pivco::{ByteOptions, EncodedBytes, JointEffort, PivcoTree, PivcoTreeMode};
use pivco_cuda::{CudaDecoder, Kernel};
const KERNELS: &[Kernel] = &[Kernel::General, Kernel::Specialized];

fn check(input: &[u8], opts: ByteOptions) {
    let encoded = EncodedBytes::encode(input, opts).unwrap();
    assert_eq!(encoded.decode().unwrap(), input);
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
    for block_size in [1, 7, 31, 33, 257, 4096] {
        check(
            &mixed[..8201],
            ByteOptions::op_pha().with_block_size(block_size),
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
    let mut counts = [0u64; 256];
    let (mut a, mut b) = (1u64, 1u64);
    for count in &mut counts[..40] {
        *count = a;
        (a, b) = (b, a + b);
    }
    let tree = PivcoTree::from_histogram(&counts, PivcoTreeMode::Huffman, false);
    assert!(tree.max_internal_depth() >= 10);
    let input: Vec<u8> = (0..131077).map(|i| (i % 40) as u8).collect();
    let encoded = cpu_reference::encode(&input, tree, ByteOptions::pha()).unwrap();
    assert_eq!(encoded.decode().unwrap(), input);
    let mut decoder = CudaDecoder::new(encoded.as_view()).unwrap();
    for &kernel in KERNELS {
        let mut output = vec![0xa5; input.len()];
        decoder.time_device_graph(kernel, 2, &mut output).unwrap();
        assert_eq!(output, input);
    }
}
#[test]
fn sparse_and_rans_both_polarities_and_corruption() {
    for stride in [3, 7, 20, 100, 1000] {
        for invert in [false, true] {
            let input: Vec<u8> = (0..32763)
                .map(|i| u8::from((i % stride == 1) ^ invert))
                .collect();
            check(&input, ByteOptions::op_pha());
        }
    }
    // Corrupt the body, retaining structurally valid split headers. A GPU decoder must not
    // silently accept out-of-range sparse indices, bad rANS states, or false populations.
    for (input, opts, kind) in [
        (
            (0..32768)
                .map(|i| u8::from(i % 1000 == 1))
                .collect::<Vec<_>>(),
            ByteOptions::op_pha(),
            17,
        ),
        (
            (0..32768).map(|i| u8::from(i % 20 == 7)).collect(),
            ByteOptions::op_pha(),
            32,
        ),
        (
            (0..32768).map(|i| (i % 3) as u8).collect(),
            ByteOptions::op_ph().with_allow_flat(false),
            16,
        ),
    ] {
        let enc = EncodedBytes::encode(&input, opts).unwrap();
        let plan = pivco::gpu::DecodePlan::new(enc.as_view()).unwrap();
        let node = plan
            .nodes
            .iter()
            .find(|n| {
                if kind == 32 {
                    (32..64).contains(&n.kind)
                } else {
                    n.kind == kind
                }
            })
            .unwrap();
        let mut wire = enc.to_bytes().unwrap();
        let body = wire.len() - enc.headers().len() - enc.bodies().len() + node.src as usize;
        if kind == 17 {
            wire[body..body + 2].fill(255);
        } else if kind == 32 {
            wire[body..body + 4].fill(0);
        } else {
            wire[body] ^= 1;
        }
        let bad = EncodedBytes::from_bytes(&wire).unwrap();
        assert!(bad.decode().is_err());
        let mut decoder = CudaDecoder::new(bad.as_view()).unwrap();
        for &kernel in KERNELS {
            let mut out = vec![0xa5; input.len()];
            assert!(decoder.decode_into(&mut out, kernel).is_err());
            assert!(out.iter().all(|&b| b == 0xa5));
            assert!(decoder.time_device_graph(kernel, 2, &mut out).is_err());
            assert!(out.iter().all(|&b| b == 0xa5));
        }
    }

    // The left subtree collapses to a literal, so the root takes the packed raw
    // binary kernel. It still has a recorded population that must be checked.
    let tree = pivco::PivcoTree::from_bytes(&[1, 1, 0, 11, 0, 23, 0, 239]).unwrap();
    let input: Vec<u8> = (0..32768)
        .map(|i| if i % 3 == 0 { 239 } else { 11 })
        .collect();
    let enc = cpu_reference::encode(&input, tree, ByteOptions::ph()).unwrap();
    let plan = pivco::gpu::DecodePlan::new(enc.as_view()).unwrap();
    let root = &plan.nodes[plan.shallow_tiles[0].root as usize];
    assert_eq!(root.kind, 16);
    assert_ne!(root.left & root.right & (1 << 31), 0);
    assert!(root.expected_right <= root.n);
    let mut wire = enc.to_bytes().unwrap();
    let body = wire.len() - enc.headers().len() - enc.bodies().len() + root.src as usize;
    wire[body] ^= 1;
    let bad = EncodedBytes::from_bytes(&wire).unwrap();
    assert!(bad.decode().is_err());
    let mut decoder = CudaDecoder::new(bad.as_view()).unwrap();
    for &kernel in KERNELS {
        let mut output = vec![0xa5; input.len()];
        assert!(decoder.time_device_graph(kernel, 2, &mut output).is_err());
        assert!(output.iter().all(|&byte| byte == 0xa5));
    }
}

#[path = "support/rans.rs"]
mod rans;

#[test]
fn every_rans_table_flip_and_partial_stripe() {
    rans::every_table(|view, expected, table, flip| {
        let n = view.len();
        let mut decoder = CudaDecoder::new(view).unwrap();
        for &kernel in KERNELS {
            let mut out = vec![0; n];
            decoder.decode_into(&mut out, kernel).unwrap();
            assert_eq!(out, expected, "table={table}, flip={flip}, n={n}");
        }
    });
}

#[path = "support/cpu_reference.rs"]
mod cpu_reference;

#[test]
fn golden_streams_match_cpu() -> pivco::Result<()> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/golden/v1");
    let mut checked = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|ext| ext != "pvco") {
            continue;
        }
        let encoded = EncodedBytes::from_bytes(&std::fs::read(&path).unwrap())?;
        let expected = encoded.decode()?;
        let mut gpu = CudaDecoder::new(encoded.as_view())?;
        for &kernel in KERNELS {
            let mut output = vec![0xa5; expected.len()];
            gpu.decode_into(&mut output, kernel)?;
            assert_eq!(expected, output, "{path:?}");
        }
        checked += 1;
    }
    assert!(checked > 0);
    Ok(())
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
            for block_size in [257, 32768] {
                let encoded = cpu_reference::encode(
                    &data,
                    tree.clone(),
                    ByteOptions::ph().with_block_size(block_size),
                )
                .unwrap();
                assert_eq!(encoded.decode().unwrap(), data);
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
        check(
            &input[..input.len() - tail],
            ByteOptions::ph().with_block_size(1025),
        );
    }
}

#[test]
fn mixed_binary_entropy_blocks_and_unaligned_tail() {
    let block = 32767;
    let input: Vec<u8> = (0..block * 4 + 23)
        .map(|i| {
            let stride = [2, 17, 1024, 1, 3][i / block];
            if i % stride == 0 { 249 } else { 17 }
        })
        .collect();
    let opts = ByteOptions::pha()
        .with_block_size(block)
        .with_segment_blocks(0);
    let encoded = EncodedBytes::encode(&input, opts).unwrap();
    let plan = pivco::gpu::DecodePlan::new(encoded.as_view()).unwrap();
    assert!(plan.nodes.iter().any(|n| (17..=18).contains(&n.kind)));
    assert!(plan.nodes.iter().any(|n| (32..64).contains(&n.kind)));
    check(&input, opts);
}

#[test]
fn rans_refill_rejects_missing_words_at_the_end_of_the_wire() {
    // All states are legal, but the declared stream ends after the initial
    // states or in the first shuffle window. Neither can supply enough
    // words for a full block. The general and binary paths share this reader.
    let tree = PivcoTree::from_bytes(&[1, 0, 11, 0, 239]).unwrap();
    for len in [128u16, 130, 254, 256, 258] {
        let [lo, hi] = len.to_le_bytes();
        let headers = [0x80, lo, hi];
        let mut body = (0..32)
            .flat_map(|_| (1u32 << 15).to_le_bytes())
            .collect::<Vec<_>>();
        body.resize(usize::from(len).next_multiple_of(4), 0);
        let offsets: Vec<_> = [0u32, 0, 3, body.len() as u32]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let view = pivco::BytesView::try_new(
            32768,
            32768,
            std::slice::from_ref(&tree),
            &[],
            &offsets,
            &headers,
            &body,
        )
        .unwrap();
        assert!(view.decode().is_err());
        let mut decoder = CudaDecoder::new(view).unwrap();
        for &kernel in KERNELS {
            let mut out = vec![0xa5; view.len()];
            assert!(decoder.decode_into(&mut out, kernel).is_err());
            assert!(out.iter().all(|&v| v == 0xa5));
        }
    }
}
