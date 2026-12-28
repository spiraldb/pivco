// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
#![cfg(all(feature = "metal", target_os = "macos"))]
use pivco::{ByteOptions, BytesView, EncodedBytes, PivcoTree, Result};
use pivco_metal::{MetalDecoder, MetalDevice};

#[path = "../../gpu-support/tests/cpu_reference.rs"]
mod cpu_reference;
#[path = "../../gpu-support/tests/fixtures.rs"]
mod fixtures;
#[path = "../../gpu-support/tests/golden.rs"]
mod golden;
#[path = "../../gpu-support/tests/layouts.rs"]
mod layouts;
#[path = "../../gpu-support/tests/rans.rs"]
mod rans;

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
    let seconds = decoder.time_device(2, &mut out)?;
    if expected.is_empty() {
        assert_eq!(seconds, 0.);
    } else {
        assert!(seconds > 0.);
    }
    assert_eq!(&out[..expected.len()], expected);
    assert_eq!(&out[expected.len()..], &[0xa5; 19]);
    Ok(())
}

// Reuse a device per group to amortize pipeline compilation on virtual Macs.
// The test harness captures the last case name even if an assertion panics.
macro_rules! cases {
    ($($case:expr),+ $(,)?) => {{
        $(
            eprintln!("running {}", stringify!($case));
            $case?;
        )+
        Ok(())
    }};
}

#[test]
#[ignore = "requires a Metal device"]
fn shared_decoder_parity() -> Result<()> {
    let device = device();
    let check = |view: BytesView<'_>, expected: &[u8]| verify(&device, view, expected);
    cases!(
        golden_streams_match_cpu(&device),
        layouts::horizontal_windows_with_unaligned_blocks_and_short_tails(check),
        layouts::vertical_roots_children_and_horizontal_tails(1, check),
        layouts::vertical_roots_children_and_horizontal_tails(197, check),
        layouts::native_raw_blocks_nonzero_offsets_and_corruption(check),
        layouts::shallow_merges_cover_all_routing_bytes(check),
        every_rans_table_flip_and_partial_stripe(&device),
    )
}

#[test]
#[ignore = "requires a Metal device"]
fn validation_and_recovery() -> Result<()> {
    let device = device();
    let check = |view: BytesView<'_>, expected: &[u8]| verify(&device, view, expected);
    let invalid = |view: BytesView<'_>| reject(&device, view);
    cases!(
        corrupt_bitmaps_leave_output_untouched(&device),
        rans::truncated_refills(invalid),
        rank_limits_and_inactive_child(&device),
        fixtures::malformed_sparse_indices_states_and_population(check, invalid),
        rans::exact_word_consumption_and_terminal_states(check, invalid),
    )
}

#[test]
#[ignore = "requires a Metal device"]
fn layouts_and_batch_reuse() -> Result<()> {
    let device = device();
    cases!(
        modes_tails_and_sliced_columns(&device),
        flat_roots_children_and_unaligned_block_tails(&device),
        batch_includes_empty_literal_entropy_and_deep_splits(&device),
        restage_batches_can_grow_shrink_and_change_routes(&device),
    )
}

fn golden_streams_match_cpu(device: &MetalDevice) -> Result<()> {
    device.check_abi()?;
    golden::streams(|view, expected, path| {
        eprintln!("golden stream {}", path.display());
        verify(device, view, expected)
    })
}

fn modes_tails_and_sliced_columns(device: &MetalDevice) -> Result<()> {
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
            verify(device, bytes.as_view(), &data)?;
            if bytes.num_blocks() > 1 {
                verify(
                    device,
                    bytes.as_view().slice_blocks(1..bytes.num_blocks())?,
                    &data[1024..],
                )?;
            }
        }
    }
    Ok(())
}

fn corrupt_bitmaps_leave_output_untouched(device: &MetalDevice) -> Result<()> {
    fixtures::corrupt_bitmaps(|good, bad, data| {
        assert!(bad.decode().is_err());
        let mut decoder = MetalDecoder::new(device, good)?;
        let mut out = vec![0xa5; data.len() + 19];
        // Run twice on the same buffers. An invalid decode must
        // leave the caller's bytes alone, and its status must not poison a
        // subsequent valid submission or hide a later error.
        for _ in 0..2 {
            decoder = decoder.restage_batch(&[bad])?;
            for _ in 0..2 {
                assert!(decoder.decode_into(&mut out).is_err());
                assert!(out.iter().all(|&v| v == 0xa5));
                assert!(decoder.time_device(2, &mut out).is_err());
                assert!(out.iter().all(|&v| v == 0xa5));
            }
            decoder = decoder.restage_batch(&[good])?;
            decoder.time_device(2, &mut out)?;
            assert_eq!(&out[..data.len()], data);
            assert_eq!(&out[data.len()..], &[0xa5; 19]);
            out.fill(0xa5);
        }
        verify(device, good, data)
    })
}

fn every_rans_table_flip_and_partial_stripe(device: &MetalDevice) -> Result<()> {
    rans::every_table(|view, expected, table, flip| {
        verify(device, view, expected)
            .unwrap_or_else(|e| panic!("table={table}, flip={flip}, n={}: {e}", view.len()));
    });
    Ok(())
}

fn flat_roots_children_and_unaligned_block_tails(device: &MetalDevice) -> Result<()> {
    for marker in (2..=8u8).chain(0x12..=0x17) {
        let depth = marker & 15;
        let symbols: Vec<_> = (0..1u16 << depth)
            .map(|i| (i as u8).wrapping_mul(197))
            .collect();
        for parent in [false, true] {
            if parent && depth == 8 {
                continue;
            }
            let mut wire = if parent { vec![1, 0, 255] } else { Vec::new() };
            wire.push(marker);
            wire.extend_from_slice(&symbols);
            let tree = PivcoTree::from_bytes(&wire)?;
            let input: Vec<_> = (0..65539)
                .map(|i| {
                    if parent && i % 7 == 0 {
                        255
                    } else {
                        symbols[(i + i / 13) % symbols.len()]
                    }
                })
                .collect();
            let opts = ByteOptions::ph().with_block_size(32767);
            let encoded = cpu_reference::encode(&input, tree, opts)?;
            verify(device, encoded.as_view(), &input)?;
            verify(
                device,
                encoded.as_view().slice_blocks(1..3)?,
                &input[32767..],
            )?;
        }
    }
    Ok(())
}

fn rank_limits_and_inactive_child(device: &MetalDevice) -> Result<()> {
    // A literal on the left, a pair on the right. Both the complete and
    // empty right subtree are legal even with an explicit raw bitmap.
    let tree = [PivcoTree::from_bytes(&[1, 0, 11, 1, 0, 23, 0, 239])?];
    let make_offsets = |headers: u32, body: u32| {
        [0u32, 0, headers, body]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>()
    };
    let full_offsets = make_offsets(4, 8192);
    let full_bits = vec![0xff; 8192];
    let full = BytesView::try_new(
        32768,
        32768,
        &tree,
        &[],
        &full_offsets,
        &[0, 0, 128, 0],
        &full_bits,
    )?;
    let small_offsets = make_offsets(3, 4);
    let small = BytesView::try_new(31, 32768, &tree, &[], &small_offsets, &[0; 3], &[0; 4])?;
    let expected = [vec![11; 31], vec![239; 32768]].concat();
    // The last exclusive rank of the full column is 32736.
    let mut decoder = device.prepare_batch(&[small, full])?;
    assert_eq!(decoder.decode_shared()?, expected);
    let bad = BytesView::try_new(
        31,
        32768,
        &tree,
        &[],
        &small_offsets,
        &[0; 3],
        &[1, 0, 0, 0],
    )?;
    reject(device, bad)?;
    let mut decoder = device.prepare_batch(&[bad, full])?;
    let mut output = vec![0xa5; expected.len()];
    for _ in 0..2 {
        assert!(decoder.time_device(3, &mut output).is_err());
        assert!(output.iter().all(|&b| b == 0xa5));
    }
    // A bad column at the end of a large batch must still leave the output alone.
    let mut views = vec![full; 384];
    views.push(bad);
    let mut decoder = device.prepare_batch(&views)?;
    let mut output = vec![0xa5; 384 * full.len() + bad.len()];
    assert!(decoder.time_device(3, &mut output).is_err());
    assert!(output.iter().all(|&b| b == 0xa5));
    Ok(())
}

fn reject(device: &MetalDevice, view: BytesView<'_>) -> Result<()> {
    assert!(view.decode().is_err());
    let mut decoder = device.prepare(view)?;
    for _ in 0..2 {
        let mut output = vec![0xa5; view.len()];
        assert!(decoder.decode_into(&mut output).is_err());
        assert!(output.iter().all(|&b| b == 0xa5));
        assert!(decoder.time_device(2, &mut output).is_err());
        assert!(output.iter().all(|&b| b == 0xa5));
    }
    Ok(())
}

fn batch_includes_empty_literal_entropy_and_deep_splits(device: &MetalDevice) -> Result<()> {
    let tree = fixtures::deep_tree();
    let deep: Vec<_> = (0..65539).map(|i| (i % 40) as u8).collect();
    let flag: Vec<_> = (0..32768).map(|i| u8::from(i % 18 == 0)).collect();
    let flat: Vec<_> = (0..32768).map(|i| (i % 16) as u8).collect();
    let columns = [
        EncodedBytes::encode(&[], ByteOptions::ph())?,
        EncodedBytes::encode(&[65; 1031], ByteOptions::pha())?,
        EncodedBytes::encode(&flag, ByteOptions::pha())?,
        cpu_reference::encode(&deep, tree, ByteOptions::ph())?,
        EncodedBytes::encode(&flat, ByteOptions::ph())?,
    ];
    let views = columns.each_ref().map(EncodedBytes::as_view);
    for view in views {
        verify(device, view, &view.decode()?)?;
    }
    // Restage into larger plans to exercise buffer reuse.
    let mut decoder = device.prepare_batch(&[views[3]; 5])?;
    assert_eq!(decoder.decode_shared()?, deep.repeat(5));
    let expected = [&[65; 1031][..], &flag, &deep, &flat].concat();
    decoder = decoder.restage_batch(&views.repeat(4))?;
    assert_eq!(decoder.decode_shared()?, expected.repeat(4));
    decoder = decoder.restage_batch(&views.repeat(32))?;
    drop(columns);
    let expected = expected.repeat(32);
    assert_eq!(decoder.decode_shared()?, expected);
    let mut actual = vec![0; expected.len()];
    decoder.decode_into(&mut actual)?;
    assert_eq!(actual, expected);
    assert!(decoder.time_device(0, &mut actual).is_err());
    Ok(())
}

fn restage_batches_can_grow_shrink_and_change_routes(device: &MetalDevice) -> Result<()> {
    let flags: Vec<_> = (0..65541).map(|i| u8::from(i % 43 < 2)).collect();
    let text: Vec<_> = (0..42003).map(|i| (i % 7) as u8).collect();
    let a = EncodedBytes::encode(&flags, ByteOptions::pha())?;
    let b = EncodedBytes::encode(&text, ByteOptions::ph().with_allow_flat(false))?;
    let literal = EncodedBytes::encode(&[99; 17], ByteOptions::ph())?;
    let (a, b, c) = (a.as_view(), b.as_view(), literal.as_view());
    let mut decoder = device.prepare_batch(&[])?;
    for views in [&[c][..], &[a, b, c], &[c, b, a], &[b], &[], &[a]] {
        let mut expected = Vec::new();
        for view in views {
            expected.extend(view.decode()?);
        }
        decoder = decoder.restage_batch(views)?;
        assert_eq!(decoder.decode_shared()?, expected);
        let mut dst = vec![31; expected.len() + 9];
        decoder.time_device(3, &mut dst)?;
        assert_eq!(&dst[..expected.len()], expected);
        assert_eq!(&dst[expected.len()..], &[31; 9]);
    }
    Ok(())
}
