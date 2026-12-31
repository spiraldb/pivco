// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Layouts shared by the CUDA and Metal decoders. Each backend checks
//! both its general and optimized paths against the supplied bytes.
use super::cpu_reference;
use pivco::{BytesView, PivcoTree, Result, advanced::ByteOptions, gpu::DecodePlan};

pub fn horizontal_windows_with_unaligned_blocks_and_short_tails(
    verify: impl Fn(BytesView<'_>, &[u8]) -> Result<()>,
) -> Result<()> {
    for depth in [2u8, 3] {
        let symbols: Vec<_> = (0..1u8 << depth).map(|i| i.wrapping_mul(197)).collect();
        let mut wire = vec![depth];
        wire.extend_from_slice(&symbols);
        let tree = PivcoTree::from_bytes(&wire)?;
        // Each window starts on a different code. A repeated first window
        // could otherwise go unnoticed for a periodic input.
        for tail in [8191, 8192, 8193, 32767, 0] {
            eprintln!("horizontal depth={depth}, tail={tail}");
            let input: Vec<_> = (0..pivco::BYTE_BLOCK_SIZE * 2 + tail)
                .map(|i| symbols[(i + i / 8192) % symbols.len()])
                .collect();
            let opts = ByteOptions::ph();
            let encoded = cpu_reference::encode(&input, tree.clone(), opts)?;
            verify(encoded.as_view(), &input)?;
            verify(
                encoded
                    .as_view()
                    .slice_blocks(1..encoded.as_view().num_blocks())?,
                &input[pivco::BYTE_BLOCK_SIZE..],
            )?;
        }
    }
    Ok(())
}

pub fn vertical_roots_children_and_horizontal_tails(
    symbol_multiplier: u8,
    verify: impl Fn(BytesView<'_>, &[u8]) -> Result<()>,
) -> Result<()> {
    for depth in 2..=7u8 {
        let symbols: Vec<u8> = (0..1u16 << depth)
            .map(|i| (i as u8).wrapping_mul(symbol_multiplier))
            .collect();
        let flat: Vec<u8> = std::iter::once(0x10 | depth)
            .chain(symbols.iter().copied())
            .collect();
        for parent in [false, true] {
            let mut wire = if parent { vec![1, 0, 255] } else { Vec::new() };
            wire.extend_from_slice(&flat);
            let tree = PivcoTree::from_bytes(&wire)?;
            for n in [1, 127, 128, 255, 256, 511, 512, 513, 32767, 32768, 65539] {
                eprintln!("vertical depth={depth}, parent={parent}, n={n}");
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
                if encoded.as_view().num_blocks() > 1 {
                    let slice = encoded
                        .as_view()
                        .slice_blocks(1..encoded.as_view().num_blocks())?;
                    verify(slice, &input[pivco::BYTE_BLOCK_SIZE..])?;
                }
            }
        }
    }
    Ok(())
}

pub fn native_raw_blocks_nonzero_offsets_and_corruption(
    verify: impl Fn(BytesView<'_>, &[u8]) -> Result<()>,
) -> Result<()> {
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
    let view = BytesView::try_new(input.len(), &tree, &[], &offsets, &[], &body)?;
    assert_eq!(DecodePlan::new(view)?.nodes[0].kind, 9);
    verify(view, &input)?;
    body[end - 1] = 1;
    assert!(BytesView::try_new(input.len(), &tree, &[], &offsets, &[], &body).is_err());
    Ok(())
}

pub fn shallow_merges_cover_all_routing_bytes(
    verify: impl Fn(BytesView<'_>, &[u8]) -> Result<()>,
) -> Result<()> {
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
        for tail in [2047, 2048, 2056, pivco::BYTE_BLOCK_SIZE] {
            let input = &input[..tail];
            eprintln!("routing depth={}, tail={tail}", tree.max_internal_depth());
            let opts = ByteOptions::ph();
            let encoded = cpu_reference::encode(input, tree.clone(), opts)?;
            let plan = DecodePlan::new(encoded.as_view())?;
            assert_eq!(plan.nodes[0].kind, 16);
            verify(encoded.as_view(), input)?;
        }
    }
    Ok(())
}
