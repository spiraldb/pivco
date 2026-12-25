// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

#![cfg(feature = "cuda")]
use pivco::{ByteOptions, EncodedBytes, JointEffort, PivcoTree, PivcoTreeMode};
use pivco_cuda::{CudaDecoder, Kernel};
const KERNELS: &[Kernel] = &[Kernel::General];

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
