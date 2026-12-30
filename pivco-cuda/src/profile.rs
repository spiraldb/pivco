// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use alloc::vec;
use pivco::{
    BytesView,
    gpu::{DecodePlan, LEAF, cost::Work},
};

#[derive(Default)]
struct Splits {
    count: u64,
    pairs: u64,
    raw: u64,
    sparse: u64,
}

#[cfg(feature = "cost")]
pub(crate) fn logical_work(plan: &DecodePlan, view: BytesView<'_>) -> Work {
    profile(plan, view).0
}

fn profile(plan: &DecodePlan, view: BytesView<'_>) -> (Work, Splits) {
    let mut splits = Splits::default();
    let mut work = Work {
        // Charge each coded block for its logical reads even when adjacent
        // blocks share one uploaded alphabet.
        read_bytes: (0..view.num_blocks())
            .map(|b| {
                let symbols = if view.block_is_raw(b) {
                    0
                } else {
                    view.block_tree(b).rank_to_sym().len()
                };
                (view.block(b).body.len() + symbols) as u64
            })
            .sum(),
        write_bytes: plan.len as u64 + 4,
        ..Default::default()
    };
    // Plans are in preorder. Resolved edges skip constant splits, so count
    // only the bitmap levels the reader actually visits. Saturate at three.
    let mut depth = vec![0u8; plan.nodes.len()];
    for (i, node) in plan.nodes.iter().enumerate() {
        if node.n == 0 {
            continue;
        }
        let n = u64::from(node.n);
        match node.kind {
            9 => work.copy_values += n,
            2..=8 | 130..=136 => {
                work.lookup_values += n;
                if node.kind >= 128 {
                    work.vertical_values += n;
                }
            }
            16..64 => {
                splits.count += 1;
                match node.kind {
                    16 => splits.raw += n,
                    17 | 18 => splits.sparse += n,
                    32..64 => work.entropy_bytes += u64::from(node.n.div_ceil(8)),
                    _ => {}
                }
                if node.has_leaf_children() {
                    splits.pairs += n;
                } else {
                    work.merge_values += n;
                }
                if depth[i] >= 2 {
                    work.third_level_values += n;
                }
                if depth[i] >= 3 {
                    work.deeper_values += n;
                }
                for child in [node.left, node.right] {
                    if child & LEAF == 0 {
                        depth[child as usize] = (depth[i] + 1).min(3);
                    }
                }
            }
            _ => {}
        }
    }
    (work, splits)
}

// Use only host-visible counts. The dispatched graph's launches and materialized
// rank words depend on device selection and cannot be inferred at encode time.
#[cfg(feature = "selector")]
/// Extract the same counters for the CPU and GPU stream models without CUDA.
/// The feature names and units form the paired-v1 calibration format.
pub fn features(
    view: BytesView<'_>,
) -> pivco::Result<alloc::collections::BTreeMap<&'static str, u64>> {
    let plan = DecodePlan::new(view)?;
    let (w, splits) = profile(&plan, view);
    let general: u64 = plan.tiles.iter().map(|t| u64::from(t.n)).sum();
    Ok(alloc::collections::BTreeMap::from([
        ("streams", 1),
        ("output", plan.len as u64),
        ("read", w.read_bytes),
        ("copy", w.copy_values),
        ("flat", w.lookup_values),
        ("vertical", w.vertical_values),
        ("splits", splits.count),
        ("pairs", splits.pairs),
        ("raw", splits.raw),
        ("sparse", splits.sparse),
        ("entropy", w.entropy_bytes),
        ("merges", w.merge_values),
        ("third", w.third_level_values),
        ("deeper", w.deeper_values),
        ("general", general),
        ("rank_words", u64::from(plan.words)),
    ]))
}

#[cfg(all(test, feature = "selector"))]
#[test]
fn read_feature_counts_shared_alphabet_per_coded_block() -> pivco::Result<()> {
    use pivco::{EncodedBytes, PivcoTree, advanced::ByteOptions};

    let mut input = [1, 2, 3, 4].repeat(pivco::BYTE_BLOCK_SIZE / 2);
    input.push(1); // A one-byte tail falls back to a raw block.
    let stream = EncodedBytes::encode_with_tree(
        &input,
        PivcoTree::from_bytes(&[2, 1, 2, 3, 4])?,
        ByteOptions::ph(),
    )?;
    let view = stream.as_view();
    assert!(view.block_is_raw(2));
    assert_eq!(DecodePlan::new(view)?.symbols.len(), 4);
    assert_eq!(features(view)?["read"], view.bodies().len() as u64 + 2 * 4);
    Ok(())
}
