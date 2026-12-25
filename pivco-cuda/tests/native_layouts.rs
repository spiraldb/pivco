// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#![cfg(feature = "cuda")]
use pivco::{ByteOptions, BytesView, PivcoTree, Result, gpu::DecodePlan};
use pivco_cuda::{CudaDecoder, Kernel};

fn verify(view: BytesView<'_>, expected: &[u8]) -> Result<()> {
    assert_eq!(view.decode()?, expected);
    let mut decoder = CudaDecoder::new(view)?;
    for kernel in [Kernel::General, Kernel::Specialized] {
        let mut output = vec![0xa5; expected.len() + 17];
        decoder.decode_into(&mut output, kernel)?;
        assert_eq!(&output[..expected.len()], expected);
        assert_eq!(&output[expected.len()..], &[0xa5; 17]);
        output.fill(0xa5);
        decoder.time_device_graph(kernel, 2, &mut output)?;
        assert_eq!(&output[..expected.len()], expected);
        assert_eq!(&output[expected.len()..], &[0xa5; 17]);
    }
    Ok(())
}

#[test]
fn horizontal_windows_with_unaligned_blocks_and_short_tails() -> Result<()> {
    for depth in [2u8, 3] {
        let symbols: Vec<_> = (0..1u8 << depth).map(|i| i.wrapping_mul(197)).collect();
        let mut wire = vec![depth];
        wire.extend_from_slice(&symbols);
        let tree = PivcoTree::from_bytes(&wire)?;
        // Each window starts on a different code. A repeated first window
        // could otherwise go unnoticed for a periodic input.
        for block in [8191, 8192, 8193, 32767, 32768] {
            let input: Vec<_> = (0..block * 2 + 8197)
                .map(|i| symbols[(i + i / 8192) % symbols.len()])
                .collect();
            let opts = ByteOptions::ph().with_block_size(block);
            let encoded = cpu_reference::encode(&input, tree.clone(), opts)?;
            verify(encoded.as_view(), &input)?;
            verify(
                encoded.as_view().slice_blocks(1..encoded.num_blocks())?,
                &input[block..],
            )?;
        }
    }
    Ok(())
}

#[test]
fn vertical_roots_children_and_horizontal_tails() -> Result<()> {
    for depth in 2..=7u8 {
        let symbols: Vec<u8> = (0..1u16 << depth)
            .map(|i| (i as u8).wrapping_mul(197))
            .collect();
        let flat: Vec<u8> = std::iter::once(0x10 | depth)
            .chain(symbols.iter().copied())
            .collect();
        for parent in [false, true] {
            let mut wire = if parent { vec![1, 0, 255] } else { Vec::new() };
            wire.extend_from_slice(&flat);
            let tree = PivcoTree::from_bytes(&wire)?;
            for n in [1, 127, 128, 255, 256, 511, 512, 513, 32767, 32768, 65539] {
                let input: Vec<_> = (0..n)
                    .map(|i| {
                        if parent && i % 7 == 0 {
                            255
                        } else {
                            symbols[(i * 13 + i / 17) % symbols.len()]
                        }
                    })
                    .collect();
                let encoded = cpu_reference::encode(&input, tree.clone(), ByteOptions::ph())?;
                assert!(
                    DecodePlan::new(encoded.as_view())?
                        .nodes
                        .iter()
                        .any(|node| node.kind == 128 + u32::from(depth))
                );
                verify(encoded.as_view(), &input)?;
                if encoded.num_blocks() > 1 {
                    let slice = encoded.as_view().slice_blocks(1..encoded.num_blocks())?;
                    verify(slice, &input[encoded.block_size()..])?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn native_raw_blocks_nonzero_offsets_and_corruption() -> Result<()> {
    let tree = [PivcoTree::single_symbol(3)];
    let input: Vec<u8> = (0..257).map(|i| (i as u8).wrapping_mul(197)).collect();
    let mut body = vec![0xcc; 12];
    body.extend_from_slice(&input);
    body.resize(body.len().next_multiple_of(4), 0);
    let end = body.len();
    let offsets: Vec<_> = [0u32, 12, 0, end as u32 | (1 << 31)]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    body.extend_from_slice(&[0xcc; 16]);
    let view = BytesView::try_new(input.len(), 32768, &tree, &[], &offsets, &[], &body)?;
    assert_eq!(DecodePlan::new(view)?.nodes[0].kind, 9);
    verify(view, &input)?;
    body[end - 1] = 1;
    assert!(BytesView::try_new(input.len(), 32768, &tree, &[], &offsets, &[], &body).is_err());
    Ok(())
}

#[path = "support/cpu_reference.rs"]
mod cpu_reference;

#[test]
fn mixed_native_and_deep_blocks_share_checked_traversal() -> Result<()> {
    let trees = [
        PivcoTree::from_bytes(&[1, 0, 251, 1, 0, 250, 1, 0, 249, 2, 0, 1, 2, 3])?,
        PivcoTree::from_bytes(&[0x13, 0, 1, 2, 3, 4, 5, 6, 7])?,
    ];
    let mut encoder = pivco::ByteEncoder::new();
    let (mut input, mut headers, mut bodies, mut segments) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut offsets = vec![0; 8];
    for b in 0..9 {
        let values: Vec<u8> = (0..32768)
            .map(|i| match b % 3 {
                0 => match i % 31 {
                    0 => 251,
                    1 => 250,
                    2 => 249,
                    _ => (i % 4) as u8,
                },
                1 => (i % 8) as u8,
                _ => (i as u8).wrapping_mul(197),
            })
            .collect();
        let t = usize::from(b % 3 == 1);
        segments.extend_from_slice(&(t as u16).to_le_bytes());
        if b % 3 == 2 {
            bodies.extend_from_slice(&values);
        } else {
            encoder.encode_block(&trees[t], &values, false, &mut headers, &mut bodies)?;
        }
        offsets.extend_from_slice(&(headers.len() as u32).to_le_bytes());
        offsets.extend_from_slice(
            &((bodies.len() as u32) | if b % 3 == 2 { 1 << 31 } else { 0 }).to_le_bytes(),
        );
        input.extend_from_slice(&values);
    }
    let view = BytesView::try_new(
        input.len(),
        32768,
        &trees,
        &segments,
        &offsets,
        &headers,
        &bodies,
    )?;
    let plan = DecodePlan::new(view)?;
    assert!(!plan.tiles.is_empty() && !plan.shallow_tiles.is_empty());
    verify(view, &input)?;
    verify(view.slice_blocks(1..8)?, &input[32768..8 * 32768])?;
    Ok(())
}

#[test]
fn vertical_sibling_and_collapsed_binary_validate_population() -> Result<()> {
    // The unused symbol 12 collapses a branch. Its parent becomes a direct
    // binary lookup, but the encoded population must still be validated.
    let tree = PivcoTree::from_bytes(&[1, 1, 1, 0, 11, 0, 12, 0, 23, 0x12, 37, 38, 39, 40])?;
    let input: Vec<u8> = (0..65539)
        .map(|i| [11, 37, 23, 38, 11, 39, 23, 40][i % 8])
        .collect();
    let encoded = cpu_reference::encode(&input, tree, ByteOptions::ph().with_block_size(32767))?;
    verify(encoded.as_view(), &input)?;
    let plan = DecodePlan::new(encoded.as_view())?;
    let root = &plan.nodes[0];
    assert_eq!(plan.nodes[root.right as usize].kind, 130);
    let binary = &plan.nodes[root.left as usize];
    assert_eq!(binary.kind, 16);
    assert_ne!(binary.left & binary.right & (1 << 31), 0);
    assert!(binary.expected_right <= binary.n);
    let mut wire = encoded.to_bytes()?;
    let index = wire.len() - encoded.headers().len() - encoded.bodies().len() + binary.src as usize;
    wire[index] ^= 1;
    let corrupt = pivco::EncodedBytes::from_bytes(&wire)?;
    assert!(corrupt.decode().is_err());
    let mut decoder = CudaDecoder::new(corrupt.as_view())?;
    for kernel in [Kernel::General, Kernel::Specialized] {
        let mut output = vec![0xa5; input.len()];
        assert!(decoder.time_device_graph(kernel, 2, &mut output).is_err());
        assert!(output.iter().all(|&byte| byte == 0xa5));
    }
    // A corrupt column on a secondary stream must fail the whole replay.
    let mut columns = [CudaDecoder::new(encoded.as_view())?, decoder];
    let mut batch = pivco_cuda::CudaBatch::new(&mut columns, 2)?;
    let mut valid = vec![0; input.len()];
    let mut invalid = vec![0xa5; input.len()];
    let mut outputs = [valid.as_mut_slice(), invalid.as_mut_slice()];
    assert!(batch.decode_into(&mut outputs).is_err());
    assert!(batch.time_device_graph(2, &mut outputs).is_err());
    assert!(invalid.iter().all(|&byte| byte == 0xa5));
    Ok(())
}

#[test]
fn shallow_merges_cover_all_routing_bytes() -> Result<()> {
    // Every eight rows select a different subset from the right child.
    // Vary child ranks across word boundaries and exhaust the left child
    // before the final all-right window.
    let trees = [
        PivcoTree::from_bytes(&[1, 2, 0, 1, 2, 3, 2, 4, 5, 6, 7])?,
        PivcoTree::from_bytes(&[
            1, 1, 1, 0, 0, 0, 1, 1, 0, 2, 0, 3, 1, 1, 0, 4, 0, 5, 1, 0, 6, 0, 7,
        ])?,
    ];
    let mut input = Vec::new();
    let mut counts = [0usize; 2];
    for mask in (0..=255).cycle().take(4096) {
        for bit in 0..8 {
            let side = (mask >> bit) & 1;
            let i = counts[side];
            input.push((4 * side + (i + i / 7) % 4) as u8);
            counts[side] += 1;
        }
    }
    for tree in trees {
        for block in [2047, 2048, 2056, 32768] {
            let opts = ByteOptions::ph().with_block_size(block);
            let encoded = cpu_reference::encode(&input, tree.clone(), opts)?;
            let plan = DecodePlan::new(encoded.as_view())?;
            assert_eq!(plan.nodes[0].kind, 16);
            verify(encoded.as_view(), &input)?;
        }
    }
    Ok(())
}

#[test]
fn grouped_rans_table_boundaries_and_partial_block() -> Result<()> {
    // The root has one leaf and one flat child, so every bitmap goes through
    // rank preparation. Interleave tables and end with a partial warp group.
    let tree = PivcoTree::from_bytes(&[1, 0, 13, 2, 25, 54, 97, 210])?;
    let block = 4096;
    let input: Vec<u8> = (0..2051 * block)
        .map(|i| {
            let stride = [5, 9, 17, 2][(i / block) % 4];
            if i % stride == 0 {
                [25, 54, 97, 210][(i / stride) % 4]
            } else {
                13
            }
        })
        .collect();
    let encoded = cpu_reference::encode(&input, tree, ByteOptions::pha().with_block_size(block))?;
    let plan = DecodePlan::new(encoded.as_view())?;
    assert_eq!(plan.bitmaps.len(), 2051);
    let mut tables = 0u32;
    let mut last = 0;
    for &job in &plan.bitmaps {
        let node = plan.nodes[job as usize];
        if (32..64).contains(&node.kind) {
            tables |= 1 << (node.kind & 15);
            last = node.src as usize;
        }
    }
    assert!(tables.count_ones() >= 2);
    verify(encoded.as_view(), &input)?;
    let mut wire = encoded.to_bytes()?;
    let start = wire.len() - encoded.headers().len() - encoded.bodies().len() + last;
    wire[start..start + 4].fill(0);
    let bad = pivco::EncodedBytes::from_bytes(&wire)?;
    assert!(bad.decode().is_err());
    let mut gpu = CudaDecoder::new(bad.as_view())?;
    let mut output = vec![0xa5; input.len()];
    assert!(gpu.decode_into(&mut output, Kernel::Specialized).is_err());
    assert!(output.iter().all(|&b| b == 0xa5));
    Ok(())
}

#[test]
fn deep_chains_and_rare_subtrees_share_a_batch() -> Result<()> {
    // Alternate the literal side at every level. The first symbol is the
    // common one in even blocks. Odd blocks exercise the full chain.
    let mut tree = vec![0, 11];
    for i in (0..11).rev() {
        let mut parent = vec![1];
        if i % 2 == 0 {
            parent.extend_from_slice(&[0, i]);
            parent.extend(tree);
        } else {
            parent.extend(tree);
            parent.extend_from_slice(&[0, i]);
        }
        tree = parent;
    }
    let tree = PivcoTree::from_bytes(&tree)?;
    let block = 32768;
    let input: Vec<_> = (0..block * 257 + 123)
        .map(|i| {
            let j = i % block;
            if i / block % 2 == 1 {
                (j % 12) as u8
            } else if j % 8 == 0 {
                1 + ((j / 8) % 11) as u8
            } else {
                0
            }
        })
        .collect();
    let encoded = cpu_reference::encode(&input, tree, ByteOptions::ph().with_block_size(block))?;
    let view = encoded.as_view();
    verify(view, &input)?;
    verify(view.slice_blocks(1..view.num_blocks())?, &input[block..])?;
    #[cfg(feature = "cost")]
    {
        // Reset, rank preparation, rare subtree, chain and scalar tail.
        let gpu = CudaDecoder::new(view)?;
        assert_eq!(gpu.work(Kernel::Specialized).launches, 5);
    }
    // Corrupt a counted root. A rejected bitmap must never expose output.
    let plan = DecodePlan::new(view)?;
    let root = &plan.nodes[plan.tiles[0].root as usize];
    assert_eq!(root.kind, 16);
    let mut bytes = encoded.to_bytes()?;
    let base = bytes.len() - encoded.headers().len() - encoded.bodies().len();
    bytes[base + root.src as usize] ^= 1;
    let bad = pivco::EncodedBytes::from_bytes(&bytes)?;
    let mut gpu = CudaDecoder::new(bad.as_view())?;
    let mut output = vec![0xa5; input.len()];
    assert!(gpu.decode_into(&mut output, Kernel::Specialized).is_err());
    assert!(output.iter().all(|&byte| byte == 0xa5));
    Ok(())
}

#[test]
fn broad_tree_cache_and_global_fallback() -> Result<()> {
    fn balanced(wire: &mut Vec<u8>, start: u8, size: u8) {
        if size == 1 {
            wire.extend_from_slice(&[0, start.wrapping_mul(53)]);
        } else {
            wire.push(1);
            balanced(wire, start, size / 2);
            balanced(wire, start + size / 2, size / 2);
        }
    }
    // Six ranked levels below a literal root keep the tail larger
    // than the staged merge budget. Alternating blocks route 7/16 or
    // all rows to the balanced subtree. Only the first fits the cache.
    let mut wire = vec![1, 0, 203]; // 203 is rank 255 under the permutation.
    balanced(&mut wire, 0, 128);
    let tree = PivcoTree::from_bytes(&wire)?;
    let block = 32768;
    let input: Vec<u8> = (0..block * 258)
        .map(|i| {
            if i / block % 2 == 0 && i % block < 9 * block / 16 {
                203
            } else {
                ((i % 128) as u8).wrapping_mul(53)
            }
        })
        .collect();
    let encoded = cpu_reference::encode(&input, tree, ByteOptions::ph().with_block_size(block))?;
    let view = encoded.as_view();
    verify(view, &input)?;
    verify(view.slice_blocks(1..258)?, &input[block..])?;
    #[cfg(feature = "cost")]
    {
        let gpu = CudaDecoder::new(view)?;
        assert_eq!(gpu.work(Kernel::Specialized).launches, 4);
    }
    Ok(())
}

#[test]
fn packed_groups_with_partial_tiles_and_one_sided_windows() -> Result<()> {
    // Both children need a merge. Vary the child populations modulo 16,
    // including long runs where one side ends before the final window.
    // Exceed the small-batch threshold and leave a scalar tail.
    let block = 32768;
    let input: Vec<u8> = (0..block * 257 + 37)
        .map(|i| {
            let j = i % block;
            let k = i / block % 32;
            match j {
                _ if j < 4096 + k => (j % 4) as u8,
                _ if j < 12288 + 2 * k => 4 + (j % 8) as u8,
                _ if j < 24576 + 3 * k => 12 + (j % 16) as u8,
                _ => 28 + (j % 128) as u8,
            }
        })
        .collect();
    for vertical in [0, 0x10] {
        let mut wire = vec![1, 1, 2];
        wire.extend(0..4);
        wire.push(vertical | 3);
        wire.extend(4..12);
        wire.extend([1, vertical | 4]);
        wire.extend(12..28);
        wire.push(vertical | 7);
        wire.extend(28..156);
        let tree = PivcoTree::from_bytes(&wire)?;
        let encoded =
            cpu_reference::encode(&input, tree, ByteOptions::ph().with_block_size(block))?;
        verify(encoded.as_view(), &input)?;
        // A damaged split must be rejected before its rank can address
        // another child's shared buffer.
        let plan = DecodePlan::new(encoded.as_view())?;
        let root = &plan.nodes[plan.shallow_tiles[0].root as usize];
        assert_eq!(root.kind, 16);
        let mut wire = encoded.to_bytes()?;
        let base = wire.len() - encoded.headers().len() - encoded.bodies().len();
        wire[base + root.src as usize] ^= 1;
        let corrupt = pivco::EncodedBytes::from_bytes(&wire)?;
        let mut gpu = CudaDecoder::new(corrupt.as_view())?;
        let mut output = vec![0xa5; input.len()];
        assert!(gpu.decode_into(&mut output, Kernel::Specialized).is_err());
        assert!(output.iter().all(|&b| b == 0xa5));
    }
    Ok(())
}

#[test]
fn single_merge_validates_raw_roots_before_using_shared_ranks() -> Result<()> {
    // Alternate balanced and skewed roots. PH keeps all bitmaps raw,
    // while PHA interleaves raw and entropy-coded roots in the same grid.
    // End the last bitmap on a partial word.
    let block = 32768;
    let input: Vec<u8> = (0..block * 258 - 8)
        .map(|i| {
            let j = i % block;
            let mask = if i / block % 2 == 0 { 1 } else { 31 };
            let side = u8::from(
                (((j as u32).wrapping_mul(0x9e37_79b1) >> 16)
                    ^ (j as u32).wrapping_mul(0x85eb_ca6b) >> 8)
                    & mask
                    == 0,
            );
            4 * side + (j % 4) as u8
        })
        .collect();
    for opts in [ByteOptions::ph(), ByteOptions::pha()] {
        let tree = PivcoTree::from_bytes(&[1, 2, 0, 1, 2, 3, 2, 4, 5, 6, 7])?;
        let encoded = cpu_reference::encode(&input, tree, opts.with_block_size(block))?;
        let plan = DecodePlan::new(encoded.as_view())?;
        assert!(plan.nodes.iter().any(|n| n.kind == 16));
        assert_eq!(plan.nodes.iter().any(|n| n.kind >= 32), opts.pha_enabled);
        verify(encoded.as_view(), &input)?;
        if opts.pha_enabled {
            continue;
        }
        #[cfg(feature = "cost")]
        {
            let gpu = CudaDecoder::new(encoded.as_view())?;
            let work = gpu.work(Kernel::Specialized);
            assert_eq!(work.launches, 2);
            assert_eq!(work.scan_values, 0);
        }
        let root = &plan.nodes[plan.shallow_tiles.last().unwrap().root as usize];
        let mut wire = encoded.to_bytes()?;
        let base = wire.len() - encoded.headers().len() - encoded.bodies().len();
        wire[base + root.src as usize + (root.n / 8) as usize - 1] ^= 1;
        let corrupt = pivco::EncodedBytes::from_bytes(&wire)?;
        let mut gpu = CudaDecoder::new(corrupt.as_view())?;
        let mut output = vec![0xa5; input.len()];
        assert!(gpu.decode_into(&mut output, Kernel::Specialized).is_err());
        assert!(output.iter().all(|&b| b == 0xa5));
    }
    Ok(())
}

#[test]
fn coalesced_copy_or_fill_and_tails() -> Result<()> {
    for block in [4095usize, 4096, 4097, 8192, 16384, 32768] {
        let mut random = 71u32;
        let input: Vec<_> = (0..block * 5 + 4093)
            .map(|i| {
                random ^= random << 13;
                random ^= random >> 17;
                random ^= random << 5;
                match i / block {
                    0 | 1 => 20,
                    2 | 4 => random as u8,
                    _ => 200,
                }
            })
            .collect();
        let opts = ByteOptions::ph()
            .with_block_size(block)
            .with_segment_blocks(1);
        let encoded = pivco::EncodedBytes::encode(&input, opts)?;
        verify(encoded.as_view(), &input)?;
        verify(
            encoded.as_view().slice_blocks(1..encoded.num_blocks())?,
            &input[block..],
        )?;

        // Force collapse to literal roots even when consecutive blocks
        // contain the same value. The last window must stay within its block.
        let tree = PivcoTree::from_bytes(&[1, 0, 20, 0, 200])?;
        let mut literals = vec![20; block * 3 + 13];
        literals[2 * block..3 * block].fill(200);
        let encoded = cpu_reference::encode(&literals, tree, opts)?;
        verify(encoded.as_view(), &literals)?;
    }
    Ok(())
}

#[test]
fn alternating_merge_buffers_and_corrupt_child() -> Result<()> {
    // A flat tail prevents the chain specialization. Changing the fourth
    // level population selects the three- and five-level staged paths.
    let block = 32768;
    let mut wire = vec![];
    for i in 0..5 {
        wire.extend([1, 0, i]);
    }
    wire.extend([2, 5, 6, 7, 8]);
    let tree = PivcoTree::from_bytes(&wire)?;
    for fourth in [1100, 5111] {
        let input: Vec<u8> = (0..block * 257 + 13)
            .map(|i| {
                let k = i / block % 32;
                let pos = i % block;
                match pos {
                    0..=12000 => 0,
                    12001..=22000 => 1,
                    _ if pos < block - fourth - k => 2,
                    _ if pos < block - 800 - k => 3,
                    _ if pos < block - 400 - k => 4,
                    _ => 5 + (pos % 4) as u8,
                }
            })
            .collect();
        let encoded = cpu_reference::encode(&input, tree.clone(), ByteOptions::ph())?;
        let view = encoded.as_view();
        verify(view, &input)?;
        verify(view.slice_blocks(1..encoded.num_blocks())?, &input[block..])?;

        // Changing a child population must fail before the merge can use
        // a bad rank to address the adjacent scratch window.
        let plan = DecodePlan::new(view)?;
        let child = &plan.nodes[3];
        assert_eq!(child.kind, 16);
        let mut bytes = encoded.to_bytes()?;
        let start = bytes.len() - encoded.headers().len() - encoded.bodies().len();
        bytes[start + child.src as usize] ^= 1;
        let bad = pivco::EncodedBytes::from_bytes(&bytes)?;
        let mut gpu = CudaDecoder::new(bad.as_view())?;
        let mut output = vec![0xa5; input.len()];
        assert!(gpu.decode_into(&mut output, Kernel::Specialized).is_err());
        assert!(output.iter().all(|&byte| byte == 0xa5));
    }
    Ok(())
}

#[test]
fn parallel_frequency_groups_and_general_fallback() -> Result<()> {
    let block = 32768;
    for width in [4u8, 5] {
        let head = 1u8 << width;
        let tail = head + 64;
        let mut wire = vec![1, width];
        wire.extend(0..head);
        wire.extend([1, 6]);
        wire.extend(head..tail);
        wire.push(7);
        wire.extend(tail..tail + 128);
        let tree = PivcoTree::from_bytes(&wire)?;
        // Mix one-sided windows, all residues modulo 16, and larger tails
        // that need the general merge within the same launch.
        let input: Vec<_> = (0..block * 257 + 39)
            .map(|i| {
                let j = i % block;
                let k = i / block % 17;
                let (rare, right) = match (i / block, k) {
                    (1, _) => (block / 16, block / 2),
                    (_, 16) => (4096, 5800),
                    _ => (1 + k, 5800 + 2 * k + (i / block / 17) % 2),
                };
                if j < rare {
                    tail + (j % 128) as u8
                } else if j < right {
                    head + (j % 64) as u8
                } else {
                    (j % usize::from(head)) as u8
                }
            })
            .collect();
        for opts in [ByteOptions::ph(), ByteOptions::pha()] {
            let encoded = cpu_reference::encode(&input, tree.clone(), opts.with_block_size(block))?;
            verify(encoded.as_view(), &input)?;
            if opts.pha_enabled {
                continue;
            }
            let plan = DecodePlan::new(encoded.as_view())?;
            let root = &plan.nodes[plan.shallow_tiles[0].root as usize];
            let inner = &plan.nodes[root.right as usize];
            assert_eq!(inner.kind, 16);
            let mut bytes = encoded.to_bytes()?;
            let base = bytes.len() - encoded.headers().len() - encoded.bodies().len();
            bytes[base + inner.src as usize] ^= 1;
            let corrupt = pivco::EncodedBytes::from_bytes(&bytes)?;
            let mut gpu = CudaDecoder::new(corrupt.as_view())?;
            let mut output = vec![0xa5; input.len()];
            assert!(gpu.decode_into(&mut output, Kernel::Specialized).is_err());
            assert!(output.iter().all(|&b| b == 0xa5));
        }
    }
    Ok(())
}

#[test]
fn entropy_root_fuses_with_horizontal_tail_and_checks_population() -> Result<()> {
    // Exceed the whole-block threshold. Exercise rare pairs as well as
    // packed tails with a different population in each block.
    for (block, depth) in [(32768, 1), (32768, 7), (16384, 3)] {
        let mut seed = 91u32;
        let input: Vec<u8> = (0..block * (1 + (8 << 20) / block))
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                if seed.is_multiple_of(10) {
                    1 + ((seed >> 10) & ((1 << depth) - 1)) as u8
                } else {
                    0
                }
            })
            .collect();
        let mut layout = vec![1, 0, 0, depth];
        if depth == 1 {
            layout.extend([0, 1, 0, 2]);
        } else {
            layout.extend(1..=1 << depth);
        }
        let encoded = pivco::EncodedBytes::encode_with_tree(
            &input,
            PivcoTree::from_bytes(&layout)?,
            ByteOptions::pha().with_block_size(block),
        )?;
        let plan = DecodePlan::new(encoded.as_view())?;
        let root = &plan.nodes[0];
        assert!((32..64).contains(&root.kind));
        let mut gpu = CudaDecoder::new(encoded.as_view())?;
        #[cfg(feature = "cost")]
        {
            let work = gpu.work(Kernel::Specialized);
            assert_eq!(work.launches, 2);
            assert_eq!(work.scan_values, 0);
        }
        let mut out = vec![0xa5; input.len() + 7];
        gpu.decode_into(&mut out, Kernel::Specialized)?;
        assert_eq!(&out[..input.len()], input);
        assert_eq!(&out[input.len()..], &[0xa5; 7]);
        // A flipped marker leaves the entropy stream valid but reverses
        // the population. Also test a malformed initial rANS state.
        for flip in [true, false] {
            let mut wire = encoded.to_bytes()?;
            let headers = wire.len() - encoded.headers().len();
            let body = headers - encoded.bodies().len();
            if flip {
                wire[headers] ^= 0x40;
            } else {
                let start = body + root.src as usize;
                wire[start..start + 4].fill(0);
            }
            let bad = pivco::EncodedBytes::from_bytes(&wire)?;
            assert!(bad.decode().is_err());
            let mut gpu = CudaDecoder::new(bad.as_view())?;
            out.fill(0xa5);
            assert!(
                gpu.time_device_graph(Kernel::Specialized, 2, &mut out)
                    .is_err()
            );
            assert!(out.iter().all(|&v| v == 0xa5));
        }
    }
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
    let encoded = pivco::EncodedBytes::encode_with_tree(&input, tree, options)?;
    verify(encoded.as_view(), &input)
}
