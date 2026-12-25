// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use pivco::{BytesView, gpu::DecodePlan};

pub(crate) fn logical_work(plan: &DecodePlan, view: BytesView<'_>) -> pivco::gpu::cost::Work {
    const LEAF: u32 = 1 << 31;
    let mut work = pivco::gpu::cost::Work {
        read_bytes: plan.symbols.len() as u64
            + (0..view.num_blocks())
                .map(|b| view.block(b).body.len() as u64)
                .sum::<u64>(),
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
                if node.kind >= 32 {
                    work.entropy_bytes += u64::from(node.n.div_ceil(8));
                }
                if node.left & node.right & LEAF == 0 {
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
    work
}

// Use only host-visible counts. The dispatched graph's launches and materialized
// rank words depend on device selection and cannot be inferred at encode time.
#[cfg(feature = "selector")]
/// Extract the same counters for the CPU and GPU stream models without CUDA.
/// The feature names and units form the paired-v1 calibration format.
pub fn features(
    view: BytesView<'_>,
) -> pivco::Result<std::collections::BTreeMap<&'static str, u64>> {
    let plan = DecodePlan::new(view)?;
    let w = logical_work(&plan, view);
    let mut splits = 0u64;
    let mut sparse = 0u64;
    let mut raw = 0u64;
    let mut pairs = 0u64;
    for node in &plan.nodes {
        if node.n == 0 {
            continue;
        }
        let n = u64::from(node.n);
        if (16..64).contains(&node.kind) {
            splits += 1;
            if node.kind == 16 {
                raw += n;
            }
            if matches!(node.kind, 17 | 18) {
                sparse += n;
            }
            if node.left & node.right & (1 << 31) != 0 {
                pairs += n;
            }
        }
    }
    let general: u64 = plan.tiles.iter().map(|t| u64::from(t.n)).sum();
    Ok(std::collections::BTreeMap::from([
        ("streams", 1),
        ("output", plan.len as u64),
        ("read", w.read_bytes),
        ("copy", w.copy_values),
        ("flat", w.lookup_values),
        ("vertical", w.vertical_values),
        ("splits", splits),
        ("pairs", pairs),
        ("raw", raw),
        ("sparse", sparse),
        ("entropy", w.entropy_bytes),
        ("merges", w.merge_values),
        ("third", w.third_level_values),
        ("deeper", w.deeper_values),
        ("general", general),
        ("rank_words", u64::from(plan.words)),
    ]))
}
