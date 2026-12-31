// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use super::cpu_reference;
use pivco::{BytesView, EncodedBytes, PivcoTree, Result, advanced::ByteOptions, gpu::DecodePlan};

pub fn deep_tree() -> PivcoTree {
    let mut counts = [0u64; 256];
    let (mut a, mut b) = (1, 1);
    for item in &mut counts[..40] {
        *item = a;
        (a, b) = (b, a + b);
    }
    let tree = PivcoTree::from_histogram(&counts, pivco::advanced::PivcoTreeMode::Huffman, false);
    assert!(tree.max_internal_depth() >= 10);
    tree
}

// Keep both versions alive so a backend can restage the same decoder after an error.
pub fn corrupt_bitmaps(
    mut check: impl FnMut(BytesView<'_>, BytesView<'_>, &[u8]) -> Result<()>,
) -> Result<()> {
    for (stride, phase, opts, kind) in [
        (1000, 1, ByteOptions::op_pha(), 17),
        (20, 1, ByteOptions::op_pha(), 32),
        (20, 7, ByteOptions::op_pha(), 32),
        (3, 1, ByteOptions::op_ph().with_allow_flat(false), 16),
    ] {
        let data: Vec<_> = (0..32768)
            .map(|i| {
                if kind == 16 {
                    (i % 3) as u8
                } else {
                    u8::from(i % stride == phase)
                }
            })
            .collect();
        let bytes = EncodedBytes::encode_with_options(&data, opts)?;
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
        let start = wire.len() - bytes.as_view().headers().len() - bytes.as_view().bodies().len()
            + node.src as usize;
        match kind {
            17 => wire[start..start + 2].fill(255),
            32 => wire[start..start + 4].fill(0),
            _ => wire[start] ^= 1,
        }
        let bad = EncodedBytes::from_bytes(&wire)?;
        eprintln!("corrupt bitmap kind={kind}, phase={phase}");
        check(bytes.as_view(), bad.as_view(), &data)?;
    }
    Ok(())
}

pub fn malformed_sparse_indices_states_and_population(
    verify: impl Fn(BytesView<'_>, &[u8]) -> Result<()>,
    reject: impl Fn(BytesView<'_>) -> Result<()>,
) -> Result<()> {
    for (stride, invert, kind) in [(1000, false, 17), (1000, true, 18), (20, false, 32)] {
        let input: Vec<_> = (0..32763)
            .map(|i| u8::from((i % stride == 1) ^ invert))
            .collect();
        let tree = PivcoTree::from_bytes(&[1, 0, 0, 0, 1])?;
        let encoded = cpu_reference::encode(&input, tree, ByteOptions::pha())?;
        verify(encoded.as_view(), &input)?;
        let root = DecodePlan::new(encoded.as_view())?.nodes[0];
        let start = root.src as usize;
        let mut parts = encoded.into_parts();
        if kind == 32 {
            assert!((32..64).contains(&root.kind));
            parts.bodies[start..start + 4].fill(0);
        } else {
            assert_eq!(root.kind, kind);
            parts.bodies.copy_within(start..start + 2, start + 2);
            reject(parts.try_view()?)?;
            parts.bodies[start..start + 2].fill(255);
        }
        reject(parts.try_view()?)?;
    }
    // One branch collapses to a literal, but its parent still has a population.
    let tree = PivcoTree::from_bytes(&[1, 1, 0, 11, 0, 23, 0, 239])?;
    let input: Vec<_> = (0..32768)
        .map(|i| if i % 3 == 0 { 239 } else { 11 })
        .collect();
    let encoded = cpu_reference::encode(&input, tree, ByteOptions::ph())?;
    verify(encoded.as_view(), &input)?;
    let plan = DecodePlan::new(encoded.as_view())?;
    let root = plan.nodes[plan.shallow_tiles[0].root as usize];
    assert_eq!(root.kind, 16);
    assert!(root.has_leaf_children());
    assert!(root.expected_right <= root.n);
    let mut parts = encoded.into_parts();
    parts.bodies[root.src as usize] ^= 1;
    reject(parts.try_view()?)
}
