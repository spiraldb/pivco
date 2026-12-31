// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use super::{Workspace, cpu_reference, fixtures::corrupt_bitmaps};
use pivco::{ByteOptions, EncodedBytes, Result};
use pivco::{BytesView, PivcoTree, gpu::DecodePlan};

pub fn check(w: &mut Workspace) -> Result<()> {
    assert!(!w.is_ready()?);
    assert!(w.try_finish()?.is_none());
    assert!(w.finish().is_err());
    assert!(w.decode_shared().is_err());
    let options = ByteOptions::pha().with_allow_flat(false);
    let a: Vec<_> = (0..65539).map(|i| (i % 11) as u8).collect();
    let b: Vec<_> = (0..32768).map(|i| u8::from(i % 23 == 0)).collect();
    let first = EncodedBytes::encode_with_options(&a, options)?.to_bytes()?;
    let second = EncodedBytes::encode_with_options(&b, options)?.to_bytes()?;
    let empty = EncodedBytes::encode_with_options(&[], options)?.to_bytes()?;
    for (data, wire) in [(&b, &second), (&a, &first)] {
        w.input_mut(wire.len())?.copy_from_slice(wire);
        w.submit()?;
        assert!(w.input_mut(1).is_err());
        assert!(w.prepare_batch(&[]).is_err());
        assert!(w.submit().is_err());
        assert!(w.decode_shared().is_err());
        let _ = w.is_ready()?;
        let out = w.finish()?;
        assert_eq!(out, data);
        let ptr = out.as_ptr();
        assert!(!w.is_ready()?);
        assert!(w.finish().is_err());
        assert_eq!(w.decode_shared()?.as_ptr(), ptr);
    }

    // The whole buffer is valid, but a rejected selection must not submit it.
    assert!(
        w.prepare_batch(&[0..first.len(), 0..first.len() + 1])
            .is_err()
    );
    assert!(w.submit().is_err());
    assert!(w.decode_shared().is_err());
    w.prepare_batch(core::slice::from_ref(&(0..first.len())))?;
    assert_eq!(w.decode_shared()?, a);

    // Non-contiguous, unaligned inputs and a partial interior output tile.
    let start = first.len() + 7;
    let len = start + second.len();
    let input = w.input_mut(len)?;
    let base = input.as_ptr();
    input[1..1 + first.len()].copy_from_slice(&first);
    input[start..].copy_from_slice(&second);
    assert!(
        w.prepare_batch(&[1..1 + first.len(), start..len + 1])
            .is_err()
    );
    w.prepare_batch(&[start..len, 1..1 + first.len(), start..len])?;
    let expected = [&b[..], &a, &b].concat();
    let out = w.decode_shared()?;
    assert_eq!(out, expected);
    let output = out.as_ptr();

    // Reuse both allocations, invalidating the old batch and its status.
    let input = w.input_mut(second.len())?;
    assert_eq!(input.as_ptr(), base);
    input.copy_from_slice(&second);
    // The split marker is at the start of the final header stream.
    let header = EncodedBytes::encode_with_options(&b, options)?
        .as_view()
        .headers()
        .len();
    assert!(header > 0);
    input[second.len() - header] = 0xff;
    w.submit()?;
    assert!(w.finish().is_err());
    assert!(w.decode_shared().is_err());
    w.input_mut(second.len())?.copy_from_slice(&second);
    let out = w.decode_shared()?;
    assert_eq!(out.as_ptr(), output);
    assert_eq!(out, b);
    // A valid split header with a corrupt rANS state fails in preparation.
    // A later good decode must clear the error without replacing the arena.
    let flags: Vec<_> = (0..32768).map(|i| u8::from(i % 20 == 1)).collect();
    let encoded = EncodedBytes::encode_with_options(&flags, ByteOptions::op_pha())?;
    let root = pivco::gpu::DecodePlan::new(encoded.as_view())?.nodes[0];
    assert!((32..64).contains(&root.kind));
    let valid = encoded.to_bytes()?;
    let start = valid.len() - encoded.as_view().headers().len() - encoded.as_view().bodies().len()
        + root.src as usize;
    let input = w.input_mut(valid.len())?;
    input.copy_from_slice(&valid);
    input[start..start + 4].fill(0);
    assert!(w.decode_shared().is_err());
    w.input_mut(valid.len())?.copy_from_slice(&valid);
    assert_eq!(w.decode_shared()?, flags);
    w.input_mut(empty.len())?.copy_from_slice(&empty);
    w.submit()?;
    assert!(w.is_ready()?);
    assert!(w.try_finish()?.unwrap().is_empty());
    w.input_mut(1)?[0] = 0;
    assert!(w.decode_shared().is_err());
    // Change trees within one container, with an unaligned directory,
    // a short last block and a second copy starting mid-tile.
    let block = pivco::BYTE_BLOCK_SIZE;
    let data: Vec<_> = (0..6 * block + 29)
        .map(|i| ((i / (2 * block)) * 32 + i % 11) as u8)
        .collect();
    let encoded = EncodedBytes::encode_with_options(&data, options.with_segment_blocks(2))?;
    assert!(encoded.as_view().trees().len() > 1);
    let wire = encoded.to_bytes()?;
    let end = 1 + wire.len();
    w.input_mut(end)?[1..].copy_from_slice(&wire);
    w.prepare_batch(&[1..end, 1..end])?;
    assert_eq!(w.decode_shared()?, data.repeat(2));
    specialized(w)?;
    super::golden::streams(|_, expected, path| {
        use std::io::Read;
        let mut file = std::fs::File::open(path).unwrap();
        let len = file.metadata().unwrap().len() as usize;
        file.read_exact(w.input_mut(len)?).unwrap();
        assert_eq!(w.decode_shared()?, expected, "{}", path.display());
        Ok(())
    })
}

pub fn overlap(mut a: Workspace, mut b: Workspace) -> Result<()> {
    let first = include_bytes!("../../tests/golden/v1/block_32768.pvco");
    let second = include_bytes!("../../tests/golden/v1/depth11_comb.pvco");
    a.input_mut(first.len())?.copy_from_slice(first);
    a.submit()?;
    b.input_mut(second.len())?.copy_from_slice(second);
    b.submit()?;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    let result = loop {
        if let Some(bytes) = b.try_finish()? {
            break bytes;
        }
        assert!(std::time::Instant::now() < deadline);
        std::thread::yield_now();
    };
    assert_eq!(
        result,
        EncodedBytes::from_bytes(second)?.as_view().decode()?
    );
    assert!(b.try_finish()?.is_none());
    assert_eq!(
        a.finish()?,
        EncodedBytes::from_bytes(first)?.as_view().decode()?
    );
    a.submit()?;
    drop(a);
    assert_eq!(
        b.decode_shared()?,
        EncodedBytes::from_bytes(second)?.as_view().decode()?
    );
    Ok(())
}

// Repeat a few serialized columns to reach the whole-block and indirect
// window grids without materializing another copy of the input or output.
fn specialized(w: &mut Workspace) -> Result<()> {
    use pivco::{BYTE_BLOCK_SIZE as B, PivcoTree};
    let deep: Vec<_> = (0..B).map(|i| ((i * 13 + i / 23) % 40) as u8).collect();
    let flat: Vec<_> = (0..B).map(|i| (i % 8) as u8).collect();
    let flags: Vec<_> = (0..B).map(|i| u8::from(i % 23 == 0)).collect();
    let tail = [7u8; 29];
    let columns = [
        super::cpu_reference::encode(&deep, super::fixtures::deep_tree(), ByteOptions::pha())?,
        super::cpu_reference::encode(
            &flat,
            PivcoTree::from_bytes(&[1, 2, 0, 1, 2, 3, 2, 4, 5, 6, 7])?,
            ByteOptions::ph(),
        )?,
        EncodedBytes::encode_with_options(&flags, ByteOptions::pha())?,
        EncodedBytes::encode_with_options(&tail, ByteOptions::ph())?,
    ];
    let data = [&deep[..], &flat, &flags, &tail];
    let mut wire = vec![0];
    let mut spans = Vec::new();
    for column in &columns {
        let start = wire.len();
        wire.extend(column.to_bytes()?);
        spans.push(start..wire.len());
    }
    w.input_mut(wire.len())?.copy_from_slice(&wire);
    // Change the grid sizes and scratch requirements while reusing storage.
    for (order, repeats) in [
        (&[1, 2][..], 200),
        (&[0, 1, 2, 3], 344),
        (&[0, 0, 3, 3, 0, 2], 16),
    ] {
        let ranges: Vec<_> = order
            .iter()
            .map(|&i| spans[i].clone())
            .cycle()
            .take(order.len() * repeats)
            .collect();
        w.prepare_batch(&ranges)?;
        let mut output = w.decode_shared()?;
        for &i in order.iter().cycle().take(ranges.len()) {
            let (actual, rest) = output.split_at(data[i].len());
            assert_eq!(actual, data[i]);
            output = rest;
        }
        assert!(output.is_empty());
    }
    // A framing failure must suppress all previously populated queues.
    let ranges = vec![spans[0].clone(); 257];
    let header = spans[0].end - columns[0].as_view().headers().len();
    let bad = w.input_mut(wire.len())?;
    bad.copy_from_slice(&wire);
    bad[header] = 0xff;
    w.prepare_batch(&ranges)?;
    assert!(w.decode_shared().is_err());
    w.input_mut(wire.len())?.copy_from_slice(&wire);
    w.prepare_batch(&ranges)?;
    assert!(w.decode_shared()?.chunks(B).all(|block| block == deep));
    Ok(())
}

// Wrap each selected block unchanged, including deliberately malformed
// headers and bodies. Sliced views can start anywhere in the source stream.
fn decode_views<'a>(w: &'a mut Workspace, views: &[BytesView<'_>]) -> Result<&'a [u8]> {
    use pivco::{ContainerHeader, FormatFeatures};
    let mut wire = Vec::new();
    let mut ranges = Vec::new();
    for view in views {
        for i in 0..view.num_blocks() {
            let start = wire.len();
            let tree = view.block_tree(i);
            let bytes = tree.to_bytes();
            let header = ContainerHeader {
                version: tree.version(),
                features: FormatFeatures::NONE,
                len: view.block_len(i) as u64,
                tree_len: bytes.len() as u16,
            };
            wire.extend(header.to_bytes()?);
            wire.extend(bytes);
            wire.resize(start + (wire.len() - start).next_multiple_of(4), 0);
            let block = view.block(i);
            let body = block.body.len() as u32 | (u32::from(view.block_is_raw(i)) << 31);
            wire.extend(
                [0u32, 0, block.headers.len() as u32, body]
                    .into_iter()
                    .flat_map(u32::to_le_bytes),
            );
            wire.extend(block.body);
            wire.extend(block.headers);
            ranges.push(start..wire.len());
        }
    }
    w.input_mut(wire.len())?.copy_from_slice(&wire);
    // Corruption fixtures must reach the GPU, never fail on our wrapper.
    w.prepare_batch(&ranges).unwrap();
    w.decode_shared()
}

pub fn device_verify(w: &mut Workspace, views: &[BytesView<'_>], expected: &[u8]) -> Result<()> {
    assert_eq!(decode_views(w, views)?, expected);
    Ok(())
}

pub fn device_reject(w: &mut Workspace, views: &[BytesView<'_>]) {
    assert!(decode_views(w, views).is_err());
}

pub fn device_framing(w: &mut Workspace) -> Result<()> {
    use pivco::BYTE_BLOCK_SIZE as B;
    let input: Vec<_> = (0..2 * B + 65).map(|i| (i % 2) as u8).collect();
    let good = EncodedBytes::encode_with_options(&input, ByteOptions::ph())?;
    let view = good.as_view();
    let middle = view.slice_blocks(1..2)?;
    let tail = view.slice_blocks(2..3)?;
    let empty = view.slice_blocks(1..1)?;
    let views = [tail, empty, middle, tail];
    let expected = [&input[2 * B..], &input[B..]].concat();
    device_verify(w, &views, &expected)?;
    device_verify(w, &[], &[])?;
    let mut parts = good.clone().into_parts();
    *parts.bodies.last_mut().unwrap() = 1;
    device_reject(w, &[view, parts.try_view()?]);
    *parts.bodies.last_mut().unwrap() = 0;
    for marker in [1, 2, 3, 4, 5, 0x80, 0x90, 0xff] {
        *parts.headers.last_mut().unwrap() = marker;
        let bad = parts.try_view()?;
        assert!(DecodePlan::new(bad).is_err());
        device_reject(w, &[middle, bad]);
    }
    let data: Vec<_> = (0..1025).map(|i| (i % 3) as u8).collect();
    let mut parts =
        EncodedBytes::encode_with_options(&data, ByteOptions::ph().with_allow_flat(false))?
            .into_parts();
    parts.headers[1..3].fill(255);
    assert!(DecodePlan::new(parts.try_view()?).is_err());
    device_reject(w, &[parts.try_view()?]);
    // The directory is valid even with bad node framing. Reject lengths
    // before launching an entropy job that would read into another block.
    let trees = [PivcoTree::from_bytes(&[1, 0, 1, 0, 2])?];
    let payload = [0u8; 128];
    for header in [
        [0x80, 126, 0],
        [0xc0, 129, 0],
        [0x80, 130, 0],
        [3, 0, 0],
        [4, 5, 0],
        [0, 0, 0],
    ] {
        let offsets: Vec<_> = [0u32, 0, 3, 128]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let bad = BytesView::try_new(256, &trees, &[], &offsets, &header, &payload)?;
        assert!(DecodePlan::new(bad).is_err());
        device_reject(w, &[bad, middle]);
    }
    // This split consumes a 33-byte bitmap, then a sparse pair with
    // one byte of alignment padding and a single position.
    let trees = [PivcoTree::from_bytes(&[1, 0, 1, 1, 0, 2, 0, 3])?];
    let offsets: Vec<_> = [0u32, 0, 6, 36]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let header = [0, 64, 0, 3, 1, 0];
    let mut payload = [0u8; 36];
    payload[..8].fill(255);
    for pad in [0, 1] {
        payload[33] = pad;
        let v = BytesView::try_new(257, &trees, &[], &offsets, &header, &payload)?;
        if pad == 0 {
            device_verify(w, &[v], &v.decode()?)?;
        } else {
            assert!(DecodePlan::new(v).is_err());
            device_reject(w, &[v]);
        }
    }
    corrupt_bitmaps(|valid, bad, _| {
        device_reject(w, &[valid, bad]);
        Ok(())
    })
}

/// Exercise headers near the 32-lane and 64-byte limits, empty subtrees,
/// long bypass chains, and batches with multiple interior partial runs.
pub fn parallel_plans(w: &mut Workspace) -> Result<()> {
    use pivco::{BYTE_BLOCK_SIZE as B, PivcoTreeMode};
    for symbols in [3, 8, 17, 32, 33, 34, 65] {
        let mut hist = [0; 256];
        hist[..symbols].fill(1);
        let tree = PivcoTree::from_histogram(&hist, PivcoTreeMode::Huffman, false);
        assert_eq!(tree.internal_node_count(), symbols - 1);
        let data: Vec<u8> = (0..4 * B + 37)
            .map(|i| match i / B {
                0 => (i % symbols) as u8,
                1 => (symbols - 1) as u8,
                2 => {
                    if i % 997 == 0 {
                        (i % symbols) as u8
                    } else {
                        0
                    }
                }
                _ => ((i * 7 + i / 23) % symbols) as u8,
            })
            .collect();
        for opts in [ByteOptions::ph(), ByteOptions::pha()] {
            let encoded = cpu_reference::encode(&data, tree.clone(), opts)?;
            let v = encoded.as_view();
            let tail = v.slice_blocks(4..5)?;
            let views = [tail, v, tail, tail, v.slice_blocks(0..2)?];
            let expected = [
                &data[4 * B..],
                &data,
                &data[4 * B..],
                &data[4 * B..],
                &data[..2 * B],
            ]
            .concat();
            device_verify(w, &views, &expected)?;

            let mut parts = encoded.clone().into_parts();
            let last = v.block(0).headers.len() - 1;
            // Compare the CPU reader with the grouped and serial parsers
            // around both cutoffs. Change early and late markers, population
            // fields and alignment-sensitive header widths independently.
            if matches!(symbols, 17 | 32 | 33 | 34) {
                for i in [0, 1, 2, last / 2, last - 1, last] {
                    for mask in [1, 0x80, 0xff] {
                        parts.headers[i] ^= mask;
                        let mutated = parts.try_view()?.slice_blocks(0..1)?;
                        match DecodePlan::new(mutated).and_then(|_| mutated.decode()) {
                            Ok(bytes) => device_verify(w, &[mutated], &bytes)?,
                            Err(_) => device_reject(w, &[mutated]),
                        }
                        parts.headers[i] ^= mask;
                    }
                }
            }
            // PH with a fully populated tree ends in a literal pair.
            if !opts.pha_enabled {
                assert_eq!(parts.headers[last], 0);
                parts.headers[last] = 0xff;
                let bad = parts.try_view()?;
                assert!(DecodePlan::new(bad).is_err());
                device_reject(w, &[tail, bad, v]);
            }
        }
    }
    Ok(())
}
