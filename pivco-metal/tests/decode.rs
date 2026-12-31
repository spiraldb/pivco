// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
#![cfg(all(feature = "metal", target_os = "macos"))]
use pivco::{BytesView, EncodedBytes, PivcoTree, Result, advanced::ByteOptions, gpu::DecodePlan};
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
    workspace::device_verify(&mut Workspace::new(device), &[view], expected)?;
    let mut decoder = MetalDecoder::new(device, view)?;
    // Start on fresh buffers so the reference cannot mask missed SIMD jobs.
    for reference in [false, true] {
        decoder.set_reference(reference);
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
    }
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
        shallow_merge_stripes_and_tails(&device),
        shallow_child_windows_and_partial_words(&device),
        two_packed_children(&device),
        packed_left_windows(&device),
        narrow_pair_windows(&device),
        raw_pair_and_staged_sibling(&device),
        exhausted_packed_terminal(&device),
        batch_includes_empty_literal_entropy_and_deep_splits(&device),
        restage_batches_can_grow_shrink_and_change_routes(&device),
    )
}

fn golden_streams_match_cpu(device: &MetalDevice) -> Result<()> {
    device.check_abi()?;
    // Covers the CI runner's Apple Paravirtual device, so losing the SIMD
    // kernels there fails instead of comparing the scalar path with itself.
    if cfg!(target_arch = "aarch64") && device.name().starts_with("Apple") {
        assert_eq!(device.simd_unavailable_reason(), None);
    }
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
            let bytes = EncodedBytes::encode_with_options(&data, opts.with_segment_blocks(2))?;
            verify(device, bytes.as_view(), &data)?;
            if bytes.as_view().num_blocks() > 1 {
                verify(
                    device,
                    bytes
                        .as_view()
                        .slice_blocks(1..bytes.as_view().num_blocks())?,
                    &data[pivco::BYTE_BLOCK_SIZE..],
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
        // Exercise both paths on the same buffers. An invalid decode must
        // leave the caller's bytes alone, and its status must not poison a
        // subsequent valid submission or hide a later error.
        for reference in [false, true] {
            eprintln!("corrupt bitmap reference={reference}");
            decoder = decoder.restage_batch(&[bad])?;
            decoder.set_reference(reference);
            for _ in 0..2 {
                assert!(decoder.decode_into(&mut out).is_err());
                assert!(out.iter().all(|&v| v == 0xa5));
                assert!(decoder.time_device(2, &mut out).is_err());
                assert!(out.iter().all(|&v| v == 0xa5));
            }
            decoder = decoder.restage_batch(&[good])?;
            decoder.set_reference(reference);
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
            let opts = ByteOptions::ph();
            let encoded = cpu_reference::encode(&input, tree, opts)?;
            verify(device, encoded.as_view(), &input)?;
            verify(
                device,
                encoded.as_view().slice_blocks(1..3)?,
                &input[pivco::BYTE_BLOCK_SIZE..],
            )?;
        }
    }
    Ok(())
}

fn shallow_merge_stripes_and_tails(device: &MetalDevice) -> Result<()> {
    // Force the two-split queue. Each 32-tile column ends partway
    // through a stripe and changes the next column's alignment.
    let tree = PivcoTree::from_bytes(&[1, 0, 11, 1, 0, 23, 0, 239])?;
    let input: Vec<_> = (0..32513).map(|i| [11, 23, 239][i % 3]).collect();
    let encoded = cpu_reference::encode(&input, tree, ByteOptions::ph())?;
    let view = encoded.as_view();
    let mut decoder = device.prepare_batch(&[view; 384])?;
    for count in [384, 383, 385] {
        if count != 384 {
            decoder = decoder.restage_batch(&vec![view; count])?;
        }
        assert_eq!(decoder.decode_shared()?, input.repeat(count));
    }
    Ok(())
}

fn shallow_child_windows_and_partial_words(device: &MetalDevice) -> Result<()> {
    // A raw literal pair on the left and a literal/vertical split on the right.
    let tree =
        PivcoTree::from_bytes(&[1, 1, 0, 11, 0, 239, 1, 0, 251, 0x13, 0, 1, 2, 3, 4, 5, 6, 7])?;
    let mut columns = Vec::new();
    let mut expected = Vec::new();
    for tail in (1..=32).chain([33, 63, 64, 65, 95, 96, 97]) {
        // Permute the lanes of each root word and vary its population from 0 to 32.
        let input: Vec<_> = (0..31 * 1024 + tail)
            .map(|i| {
                if (i * 13) % 32 < (i / 32 + tail) % 33 {
                    [11, 239][(i ^ (i / 11)) & 1]
                } else if i % 5 == 0 {
                    251
                } else {
                    ((i + i / 13) % 8) as u8
                }
            })
            .collect();
        columns.push(cpu_reference::encode(
            &input,
            tree.clone(),
            ByteOptions::ph(),
        )?);
        expected.extend_from_slice(&input);
    }
    // Repeating these 32-tile columns crosses the 32,768-tile window
    // threshold with both odd and even partial SIMD groups.
    let views: Vec<_> = columns.iter().map(EncodedBytes::as_view).collect();
    for copies in [1, 32] {
        let mut decoder = device.prepare_batch(&views.repeat(copies))?;
        assert_eq!(decoder.decode_shared()?, expected.repeat(copies));
    }
    Ok(())
}

fn two_packed_children(device: &MetalDevice) -> Result<()> {
    // Visit every eight-bit selection mask, including empty and full
    // children. Varying populations cross vertical rows and packed tails.
    for (left, right) in [(2, 7), (0x16, 0x17), (0x13, 4), (5, 0x14)] {
        let l = 1 << (left & 15);
        let r = 1 << (right & 15);
        let mut wire = vec![1, left];
        wire.extend(0..l);
        wire.push(right);
        wire.extend(l..l + r);
        let tree = PivcoTree::from_bytes(&wire)?;
        let input: Vec<_> = (0..32761)
            .map(|i| {
                let code = (i * 13 + i / 8) as u8;
                if (i / 8) & (1 << (i % 8)) == 0 {
                    code % l
                } else {
                    l + code % r
                }
            })
            .collect();
        let encoded = cpu_reference::encode(&input, tree, ByteOptions::ph())?;
        let view = encoded.as_view();
        verify(device, view, &input)?;
        // Enough tiles to switch from 128 threads to a single SIMD group.
        let mut decoder = device.prepare_batch(&[view; 384])?;
        assert_eq!(decoder.decode_shared()?, input.repeat(384));
        if left == 0x16 {
            // Reuse the same buffers across the dense/paired rank boundary,
            // with several decodes in each command buffer.
            for copies in [383, 384] {
                decoder = decoder.restage_batch(&vec![view; copies])?;
                let mut out = vec![0xa5; input.len() * copies];
                decoder.time_device(3, &mut out)?;
                assert_eq!(out, input.repeat(copies));
            }
        }
    }
    Ok(())
}

fn packed_left_windows(device: &MetalDevice) -> Result<()> {
    let mut columns = Vec::new();
    let mut expected = Vec::new();
    for depth in 2..=7u8 {
        let symbols: Vec<_> = (0..1u8 << depth).collect();
        let mut wire = vec![1, depth];
        wire.extend_from_slice(&symbols);
        wire.extend_from_slice(&[1, 0, 201, 0, 255]);
        let tree = PivcoTree::from_bytes(&wire)?;
        // Each word consumes nine packed codes, cycling through all
        // starting bit offsets for width seven. After the first code,
        // the next eight can span both 32-bit loads. The right pair
        // owns the rest of the word and the final partial word.
        let input: Vec<_> = (0..32736 + usize::from(depth))
            .map(|i| {
                if i < 32736 && (i % 32 == 0 || (8..16).contains(&(i % 32))) {
                    symbols[(i * 13 + i / 32) % symbols.len()]
                } else {
                    [201, 255][i % 2]
                }
            })
            .collect();
        columns.push(cpu_reference::encode(&input, tree, ByteOptions::ph())?);
        expected.extend_from_slice(&input);
    }
    let views: Vec<_> = columns.iter().map(EncodedBytes::as_view).collect();
    // Six columns of 32 tiles repeated 171 times cross the window threshold.
    let mut decoder = device.prepare_batch(&views.repeat(171))?;
    assert_eq!(decoder.decode_shared()?, expected.repeat(171));
    Ok(())
}

// A raw pair contributes one bit, a packed group two. Exercise both
// orders, all eight-bit routing masks and all partial root words.
fn narrow_pair_windows(device: &MetalDevice) -> Result<()> {
    let group = |width, base| {
        if width == 1 {
            [1, 0, base, 0, base + 1]
        } else {
            [2, base, base + 1, base + 2, base + 3]
        }
    };
    let mut columns = Vec::new();
    let mut expected = Vec::new();
    for (a, b) in [(1, 1), (1, 2), (2, 1), (2, 2)] {
        let mut wire = vec![1, 1];
        wire.extend(group(a, 11));
        wire.extend(group(b, 23));
        wire.extend([0, 99]);
        let tree = PivcoTree::from_bytes(&wire)?;
        for tail in 1..=32 {
            let input: Vec<_> = (0..32736 + tail)
                .map(|i| {
                    let code = (i * 13 + i / 17) as u8;
                    if (i / 2048) & 1 != 0 && i % 3 == 0 {
                        99
                    } else if (i / 8) & (1 << (i % 8)) == 0 {
                        11 + code % (1 << a)
                    } else {
                        23 + code % (1 << b)
                    }
                })
                .collect();
            columns.push(cpu_reference::encode(
                &input,
                tree.clone(),
                ByteOptions::ph(),
            )?);
            expected.extend(input);
        }
    }
    let views: Vec<_> = columns.iter().map(EncodedBytes::as_view).collect();
    // The device and host schedules enter the window kernel at different sizes.
    workspace::device_verify(
        &mut Workspace::new(device),
        &views.repeat(2),
        &expected.repeat(2),
    )?;
    let mut decoder = device.prepare_batch(&views.repeat(8))?;
    for chunk in decoder.decode_shared()?.chunks(expected.len()) {
        assert_eq!(chunk, expected);
    }
    Ok(())
}

fn raw_pair_and_staged_sibling(device: &MetalDevice) -> Result<()> {
    // The left grandchild is a raw pair. The right subtree still
    // needs staging, and its addresses must follow the pair tables.
    let tree = PivcoTree::from_bytes(&[
        1, 1, 1, 0, 239, 0, 11, 0, 51, 1, 0, 10, 1, 0, 21, 2, 0, 1, 2, 3,
    ])?;
    let input: Vec<_> = (0..32761)
        .map(|i| [239, 11, 51, 10, 21, 0, 1, 2, 3][i % 9])
        .collect();
    let encoded = cpu_reference::encode(&input, tree, ByteOptions::ph())?;
    let view = encoded.as_view();
    assert_eq!(DecodePlan::new(view)?.tiles.len(), 32);
    let mut decoder = device.prepare_batch(&[view; 1023])?;
    let scratch = decoder.scratch_bytes();
    assert_eq!(decoder.decode_shared()?, input.repeat(1023));
    decoder = decoder.restage_batch(&[view; 1024])?;
    if decoder.uses_simd() {
        assert!(decoder.scratch_bytes() + 6_000_000 < scratch);
    }
    for reference in [false, true] {
        decoder.set_reference(reference);
        assert_eq!(decoder.decode_shared()?, input.repeat(1024));
    }
    Ok(())
}

fn exhausted_packed_terminal(device: &MetalDevice) -> Result<()> {
    // The last terminal is a two-bit group. After the first few rows
    // the inner split still receives input, but none for this group.
    // An unmasked packed load at its end must stay in the wire guard.
    for used in [1, 4, 7, 32] {
        let tree = PivcoTree::from_bytes(&[1, 0, 11, 1, 0, 23, 2, 1, 2, 3, 4])?;
        let input: Vec<_> = (0..32767)
            .map(|i| {
                if i < used {
                    1 + (i % 4) as u8
                } else if i % 3 == 0 {
                    23
                } else {
                    11
                }
            })
            .collect();
        let encoded = cpu_reference::encode(&input, tree, ByteOptions::ph())?;
        let view = encoded.as_view();
        let plan = DecodePlan::new(view)?;
        let packed = plan.nodes.iter().find(|n| n.kind == 2).unwrap();
        assert_eq!(packed.n, used);
        verify(device, view, &input)?;
        if used == 7 {
            // Also exhaust the terminal during the first of four steps
            // in a window, with a partial word at the end of the tile.
            let mut decoder = device.prepare_batch(&[view; 1024])?;
            assert_eq!(decoder.decode_shared()?, input.repeat(1024));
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
        &tree,
        &[],
        &full_offsets,
        &[0, 0, 128, 0],
        &full_bits,
    )?;
    let small_offsets = make_offsets(3, 4);
    let small = BytesView::try_new(31, &tree, &[], &small_offsets, &[0; 3], &[0; 4])?;
    let expected = [vec![11; 31], vec![239; 32768]].concat();
    // The single word in the first column puts the 1024-word scan at an
    // odd ushort offset. Its last exclusive rank is 32736.
    let mut decoder = device.prepare_batch(&[small, full])?;
    for reference in [false, true] {
        decoder.set_reference(reference);
        assert_eq!(decoder.decode_shared()?, expected);
    }
    let bad = BytesView::try_new(31, &tree, &[], &small_offsets, &[0; 3], &[1, 0, 0, 0])?;
    reject(device, bad)?;
    let mut decoder = device.prepare_batch(&[bad, full])?;
    let mut output = vec![0xa5; expected.len()];
    for reference in [false, true] {
        decoder.set_reference(reference);
        assert!(decoder.time_device(3, &mut output).is_err());
        assert!(output.iter().all(|&b| b == 0xa5));
    }
    // Exercise the validation barrier before a large concurrent traversal.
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
    workspace::device_reject(&mut Workspace::new(device), &[view]);
    let mut decoder = device.prepare(view)?;
    for reference in [false, true] {
        decoder.set_reference(reference);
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
        EncodedBytes::encode_with_options(&[], ByteOptions::ph())?,
        EncodedBytes::encode_with_options(&[65; 1031], ByteOptions::pha())?,
        EncodedBytes::encode_with_options(&flag, ByteOptions::pha())?,
        cpu_reference::encode(&deep, tree, ByteOptions::ph())?,
        EncodedBytes::encode_with_options(&flat, ByteOptions::ph())?,
    ];
    let views = columns.each_ref().map(EncodedBytes::as_view);
    for view in views {
        verify(device, view, &view.decode()?)?;
    }
    // Five 65-tile columns stage depth two. Restage into the larger
    // plan to exercise reuse across different pass counts.
    let mut decoder = device.prepare_batch(&[views[3]; 5])?;
    assert_eq!(decoder.decode_shared()?, deep.repeat(5));
    // Cross the staging threshold with unaligned columns, then switch
    // between the independent scalar plan and repeated SIMD dispatches.
    let expected = [&[65; 1031][..], &flag, &deep, &flat].concat();
    decoder = decoder.restage_batch(&views.repeat(4))?;
    assert_eq!(decoder.decode_shared()?, expected.repeat(4));
    // Above four MiB the dense batch also stages runs six edges down.
    decoder = decoder.restage_batch(&views.repeat(32))?;
    drop(columns);
    let expected = expected.repeat(32);
    assert_eq!(decoder.decode_shared()?, expected);
    decoder.set_reference(true);
    assert_eq!(decoder.decode_shared()?, expected);
    decoder.set_reference(false);
    let mut actual = vec![0; expected.len()];
    decoder.decode_into(&mut actual)?;
    assert_eq!(actual, expected);
    assert!(decoder.time_device(0, &mut actual).is_err());
    Ok(())
}

fn restage_batches_can_grow_shrink_and_change_routes(device: &MetalDevice) -> Result<()> {
    let flags: Vec<_> = (0..65541).map(|i| u8::from(i % 43 < 2)).collect();
    let text: Vec<_> = (0..42003).map(|i| (i % 7) as u8).collect();
    let a = EncodedBytes::encode_with_options(&flags, ByteOptions::pha())?;
    let b = EncodedBytes::encode_with_options(&text, ByteOptions::ph().with_allow_flat(false))?;
    let literal = EncodedBytes::encode_with_options(&[99; 17], ByteOptions::ph())?;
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
        decoder.set_reference(true);
        assert_eq!(decoder.decode_shared()?, expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires a Metal device"]
fn gpu_parses_block_framing() -> Result<()> {
    let mut workspace = Workspace::new(&device());
    workspace::device_framing(&mut workspace)?;
    workspace::parallel_plans(&mut workspace)
}

use pivco_metal::MetalWorkspace as Workspace;
#[path = "../../gpu-support/tests/workspace.rs"]
mod workspace;

#[test]
#[ignore = "requires a Metal device"]
fn shared_workspace() -> Result<()> {
    let device = device();
    workspace::check(&mut Workspace::new(&device))?;
    workspace::overlap(Workspace::new(&device), Workspace::new(&device))
}
