// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
#![cfg(all(feature = "metal", target_os = "macos"))]
use pivco::{ByteOptions, BytesView, EncodedBytes, PivcoTree, Result, gpu::DecodePlan};
use pivco_metal::{MetalDecoder, MetalDevice};

#[path = "../../pivco-cuda/tests/support/cpu_reference.rs"]
mod cpu_reference;

fn device() -> MetalDevice {
    MetalDevice::system_default()
        .unwrap()
        .expect("these tests require a Metal device")
}

fn verify(device: &MetalDevice, view: BytesView<'_>, expected: &[u8]) -> Result<()> {
    assert_eq!(view.decode()?, expected);
    let mut decoder = MetalDecoder::new(device, view)?;
    let mut out = vec![0xa5; expected.len() + 19];
    decoder.decode_into(&mut out)?;
    assert_eq!(&out[..expected.len()], expected);
    assert_eq!(&out[expected.len()..], &[0xa5; 19]);
    out.fill(0xa5);
    if !expected.is_empty() {
        assert!(decoder.decode_into(&mut out[..expected.len() - 1]).is_err());
    }
    assert!(decoder.time_device(0, &mut out).is_err());
    assert!(decoder.time_device(2, &mut out)? > 0.);
    assert_eq!(&out[..expected.len()], expected);
    assert_eq!(&out[expected.len()..], &[0xa5; 19]);
    Ok(())
}

#[test]
#[ignore = "requires a Metal device"]
fn golden_streams_match_cpu() -> Result<()> {
    let device = device();
    device.check_abi()?;
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/golden/v1");
    let mut checked = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|ext| ext != "pvco") {
            continue;
        }
        let bytes = EncodedBytes::from_bytes(&std::fs::read(&path).unwrap())?;
        verify(&device, bytes.as_view(), &bytes.decode()?)?;
        checked += 1;
    }
    assert!(checked > 20);
    Ok(())
}

#[test]
#[ignore = "requires a Metal device"]
fn modes_tails_and_sliced_columns() -> Result<()> {
    let device = device();
    for opts in [
        ByteOptions::ph(),
        ByteOptions::pha(),
        ByteOptions::op_ph(),
        ByteOptions::op_pha(),
    ] {
        for n in [
            0, 1, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 32767, 32768, 32769, 70003,
        ] {
            let data: Vec<u8> = (0..n)
                .map(|i| if i % 13 == 0 { (i % 251) as u8 } else { 42 })
                .collect();
            let bytes =
                EncodedBytes::encode(&data, opts.with_block_size(1024).with_segment_blocks(2))?;
            verify(&device, bytes.as_view(), &data)?;
            if bytes.num_blocks() > 1 {
                verify(
                    &device,
                    bytes.as_view().slice_blocks(1..bytes.num_blocks())?,
                    &data[1024..],
                )?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Metal device"]
fn vertical_roots_and_children() -> Result<()> {
    let device = device();
    for depth in 2..=7u8 {
        let symbols: Vec<_> = (0..1u16 << depth).map(|i| i as u8).collect();
        for parent in [false, true] {
            let mut wire = if parent { vec![1, 0, 255] } else { Vec::new() };
            wire.push(0x10 | depth);
            wire.extend_from_slice(&symbols);
            let tree = PivcoTree::from_bytes(&wire)?;
            for n in [1, 127, 128, 255, 256, 511, 512, 513, 32767, 65539] {
                let data: Vec<_> = (0..n)
                    .map(|i| {
                        if parent && i % 7 == 0 {
                            255
                        } else {
                            symbols[(i * 13 + i / 17) % symbols.len()]
                        }
                    })
                    .collect();
                let bytes = cpu_reference::encode(&data, tree.clone(), ByteOptions::ph())?;
                verify(&device, bytes.as_view(), &data)?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Metal device"]
fn corrupt_bitmaps_leave_output_untouched() -> Result<()> {
    let device = device();
    for (stride, opts, kind) in [
        (1000, ByteOptions::op_pha(), 17),
        (20, ByteOptions::op_pha(), 32),
        (3, ByteOptions::op_ph().with_allow_flat(false), 16),
    ] {
        let data: Vec<_> = (0..32768)
            .map(|i| {
                if kind == 16 {
                    (i % 3) as u8
                } else {
                    u8::from(i % stride == 1)
                }
            })
            .collect();
        let bytes = EncodedBytes::encode(&data, opts)?;
        let plan = DecodePlan::new(bytes.as_view())?;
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
        let mut wire = bytes.to_bytes()?;
        let start = wire.len() - bytes.headers().len() - bytes.bodies().len() + node.src as usize;
        match kind {
            17 => wire[start..start + 2].fill(255),
            32 => wire[start..start + 4].fill(0),
            _ => wire[start] ^= 1,
        }
        let bad = EncodedBytes::from_bytes(&wire)?;
        assert!(bad.decode().is_err());
        let mut decoder = MetalDecoder::new(&device, bad.as_view())?;
        let mut out = vec![0xa5; data.len() + 19];
        for _ in 0..2 {
            assert!(decoder.decode_into(&mut out).is_err());
            assert!(decoder.time_device(2, &mut out).is_err());
            assert!(out.iter().all(|&v| v == 0xa5));
        }
        verify(&device, bytes.as_view(), &data)?;
    }
    Ok(())
}
