// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
#![cfg(all(feature = "metal", target_os = "macos"))]
use pivco::{ByteOptions, BytesView, EncodedBytes, PivcoTree, Result, gpu::DecodePlan};
use pivco_metal::{MetalDecoder, MetalDevice};

#[path = "../../pivco-cuda/tests/support/cpu_reference.rs"]
mod cpu_reference;
#[path = "../../pivco-cuda/tests/support/rans.rs"]
mod rans;

fn device() -> MetalDevice {
    MetalDevice::system_default()
        .unwrap()
        .expect("these tests require a Metal device")
}

fn verify(device: &MetalDevice, view: BytesView<'_>, expected: &[u8]) -> Result<()> {
    assert_eq!(view.decode()?, expected);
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

#[test]
#[ignore = "requires a Metal device"]
fn golden_streams_match_cpu() -> Result<()> {
    let device = device();
    device.check_abi()?;
    if cfg!(target_arch = "aarch64") && device.name().starts_with("Apple M") {
        assert_eq!(device.simd_unavailable_reason(), None);
    }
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

#[test]
#[ignore = "requires a Metal device"]
fn truncated_rans_refills_leave_output_untouched() -> Result<()> {
    let device = device();
    let tree = PivcoTree::from_bytes(&[1, 0, 11, 0, 239])?;
    for len in [128u16, 130, 254, 256, 258] {
        let [lo, hi] = len.to_le_bytes();
        let headers = [0x80, lo, hi];
        let mut body: Vec<_> = (0..32).flat_map(|_| (1u32 << 15).to_le_bytes()).collect();
        body.resize(usize::from(len).next_multiple_of(4), 0);
        let offsets: Vec<_> = [0u32, 0, 3, body.len() as u32]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let view = BytesView::try_new(
            32768,
            32768,
            std::slice::from_ref(&tree),
            &[],
            &offsets,
            &headers,
            &body,
        )?;
        assert!(view.decode().is_err());
        let mut decoder = MetalDecoder::new(&device, view)?;
        let mut out = vec![0xa5; 32768];
        assert!(decoder.decode_into(&mut out).is_err());
        assert!(decoder.time_device(2, &mut out).is_err());
        assert!(out.iter().all(|&v| v == 0xa5));
    }
    Ok(())
}

#[test]
#[ignore = "requires a Metal device"]
fn every_rans_table_flip_and_partial_stripe() -> Result<()> {
    let device = device();
    rans::every_table(|view, expected, table, flip| {
        verify(&device, view, expected)
            .unwrap_or_else(|e| panic!("table={table}, flip={flip}, n={}: {e}", view.len()));
    });
    Ok(())
}

#[test]
#[ignore = "requires a Metal device"]
fn flat_roots_children_and_unaligned_block_tails() -> Result<()> {
    let device = device();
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
            verify(&device, encoded.as_view(), &input)?;
            verify(
                &device,
                encoded.as_view().slice_blocks(1..3)?,
                &input[32767..],
            )?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Metal device"]
fn shallow_merge_stripes_and_tails() -> Result<()> {
    let device = device();
    // Force the two-split queue. Each 32-tile column ends partway
    // through a stripe and changes the next column's alignment.
    let tree = PivcoTree::from_bytes(&[1, 0, 11, 1, 0, 23, 0, 239])?;
    let input: Vec<_> = (0..32513).map(|i| [11, 23, 239][i % 3]).collect();
    let encoded = cpu_reference::encode(&input, tree, ByteOptions::ph().with_block_size(32768))?;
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

#[test]
#[ignore = "requires a Metal device"]
fn shallow_child_windows_and_partial_words() -> Result<()> {
    let device = device();
    // A raw literal pair on the left and a literal/vertical split on the right.
    let tree =
        PivcoTree::from_bytes(&[1, 1, 0, 11, 0, 239, 1, 0, 251, 0x13, 0, 1, 2, 3, 4, 5, 6, 7])?;
    let mut columns = Vec::new();
    let mut expected = Vec::new();
    for tail in 1..=32 {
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
            ByteOptions::ph().with_block_size(32768),
        )?);
        expected.extend_from_slice(&input);
    }
    // Each column has 32 tiles. Thirty-two copies reach the 32,768-tile
    // threshold for reusing child bitmap windows.
    let views: Vec<_> = columns.iter().map(EncodedBytes::as_view).collect();
    for copies in [1, 32] {
        let mut decoder = device.prepare_batch(&views.repeat(copies))?;
        assert_eq!(decoder.decode_shared()?, expected.repeat(copies));
    }
    Ok(())
}

#[test]
#[ignore = "requires a Metal device"]
fn two_packed_children() -> Result<()> {
    let device = device();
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
        let encoded =
            cpu_reference::encode(&input, tree, ByteOptions::ph().with_block_size(32768))?;
        let view = encoded.as_view();
        verify(&device, view, &input)?;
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

#[test]
#[ignore = "requires a Metal device"]
fn packed_left_windows() -> Result<()> {
    let device = device();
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
        columns.push(cpu_reference::encode(
            &input,
            tree,
            ByteOptions::ph().with_block_size(32768),
        )?);
        expected.extend_from_slice(&input);
    }
    let views: Vec<_> = columns.iter().map(EncodedBytes::as_view).collect();
    // Six columns of 32 tiles repeated 171 times cross the window threshold.
    let mut decoder = device.prepare_batch(&views.repeat(171))?;
    assert_eq!(decoder.decode_shared()?, expected.repeat(171));
    Ok(())
}

#[test]
#[ignore = "requires a Metal device"]
fn raw_pair_and_staged_sibling() -> Result<()> {
    let device = device();
    // The left grandchild is a raw pair. The right subtree still
    // needs staging, and its addresses must follow the pair tables.
    let tree = PivcoTree::from_bytes(&[
        1, 1, 1, 0, 239, 0, 11, 0, 51, 1, 0, 10, 1, 0, 21, 2, 0, 1, 2, 3,
    ])?;
    let input: Vec<_> = (0..32761)
        .map(|i| [239, 11, 51, 10, 21, 0, 1, 2, 3][i % 9])
        .collect();
    let encoded = cpu_reference::encode(&input, tree, ByteOptions::ph().with_block_size(32768))?;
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

#[test]
#[ignore = "requires a Metal device"]
fn exhausted_packed_terminal() -> Result<()> {
    let device = device();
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
        let encoded =
            cpu_reference::encode(&input, tree, ByteOptions::ph().with_block_size(32768))?;
        let view = encoded.as_view();
        let plan = DecodePlan::new(view)?;
        let packed = plan.nodes.iter().find(|n| n.kind == 2).unwrap();
        assert_eq!(packed.n, used);
        verify(&device, view, &input)?;
        if used == 7 {
            // Also exhaust the terminal during the first of four steps
            // in a window, with a partial word at the end of the tile.
            let mut decoder = device.prepare_batch(&[view; 1024])?;
            assert_eq!(decoder.decode_shared()?, input.repeat(1024));
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Metal device"]
fn rank_limits_and_inactive_child() -> Result<()> {
    let device = device();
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
    // The single word in the first column puts the 1024-word scan at an
    // odd ushort offset. Its last exclusive rank is 32736.
    let mut decoder = device.prepare_batch(&[small, full])?;
    for reference in [false, true] {
        decoder.set_reference(reference);
        assert_eq!(decoder.decode_shared()?, expected);
    }
    let bad = BytesView::try_new(
        31,
        32768,
        &tree,
        &[],
        &small_offsets,
        &[0; 3],
        &[1, 0, 0, 0],
    )?;
    reject(&device, bad)?;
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
    let mut decoder = device.prepare(view)?;
    let mut output = vec![0xa5; view.len()];
    assert!(decoder.decode_into(&mut output).is_err());
    assert!(decoder.time_device(2, &mut output).is_err());
    assert!(output.iter().all(|&b| b == 0xa5));
    Ok(())
}

#[test]
#[ignore = "requires a Metal device"]
fn malformed_sparse_indices_states_and_population() -> Result<()> {
    let device = device();
    for (stride, invert, kind) in [(1000, false, 17), (1000, true, 18), (20, false, 32)] {
        let input: Vec<_> = (0..32763)
            .map(|i| u8::from((i % stride == 1) ^ invert))
            .collect();
        let tree = PivcoTree::from_bytes(&[1, 0, 0, 0, 1])?;
        let encoded = cpu_reference::encode(&input, tree, ByteOptions::pha())?;
        verify(&device, encoded.as_view(), &input)?;
        let root = DecodePlan::new(encoded.as_view())?.nodes[0];
        let start = root.src as usize;
        let mut parts = encoded.into_parts();
        if kind == 32 {
            assert!((32..64).contains(&root.kind));
            parts.bodies[start..start + 4].fill(0);
        } else {
            assert_eq!(root.kind, kind);
            parts.bodies.copy_within(start..start + 2, start + 2);
            reject(&device, parts.try_view()?)?;
            parts.bodies[start..start + 2].fill(255);
        }
        reject(&device, parts.try_view()?)?;
    }
    // One branch collapses to a literal, but its parent still has a population.
    let tree = PivcoTree::from_bytes(&[1, 1, 0, 11, 0, 23, 0, 239])?;
    let input: Vec<_> = (0..32768)
        .map(|i| if i % 3 == 0 { 239 } else { 11 })
        .collect();
    let encoded = cpu_reference::encode(&input, tree, ByteOptions::ph())?;
    verify(&device, encoded.as_view(), &input)?;
    let root = DecodePlan::new(encoded.as_view())?.nodes[0];
    assert_eq!(root.kind, 16);
    assert!(root.expected_right <= root.n);
    let mut parts = encoded.into_parts();
    parts.bodies[root.src as usize] ^= 1;
    reject(&device, parts.try_view()?)
}

#[test]
#[ignore = "requires a Metal device"]
fn rans_requires_exact_word_consumption_and_terminal_states() -> Result<()> {
    let device = device();
    let tree = [PivcoTree::from_bytes(&[1, 0, 11, 0, 239])?];
    // Encode one stripe of the first symbol, whose cumulative frequency is zero.
    // No lane needs a refill, so either an extra word or one wrong terminal
    // state must independently fail validation.
    let freq = pivco::gpu::rans_tables()[0] >> 19;
    let initial = |terminal: u32| ((terminal / freq) * 2048 + terminal % freq).to_le_bytes();
    for (terminal, len) in [(32768, 128u8), (32769, 128), (32768, 130)] {
        let mut body = initial(32768).repeat(31);
        body.extend_from_slice(&initial(terminal));
        body.resize(usize::from(len).next_multiple_of(4), 0);
        let headers = [0x80, len, 0];
        let offsets: Vec<_> = [0u32, 0, 3, body.len() as u32]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let view = BytesView::try_new(256, 32768, &tree, &[], &offsets, &headers, &body)?;
        if terminal == 32768 && len == 128 {
            verify(&device, view, &view.decode()?)?;
        } else {
            reject(&device, view)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Metal device"]
fn batch_includes_empty_literal_entropy_and_deep_splits() -> Result<()> {
    let device = device();
    let mut counts = [0u64; 256];
    let (mut a, mut b) = (1, 1);
    for item in &mut counts[..40] {
        *item = a;
        (a, b) = (b, a + b);
    }
    let tree = PivcoTree::from_histogram(&counts, pivco::PivcoTreeMode::Huffman, false);
    assert!(tree.max_internal_depth() >= 10);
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
        verify(&device, view, &view.decode()?)?;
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

#[test]
#[ignore = "requires a Metal device"]
fn restage_batches_can_grow_shrink_and_change_routes() -> Result<()> {
    let device = device();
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
        decoder.set_reference(true);
        assert_eq!(decoder.decode_shared()?, expected);
    }
    Ok(())
}
