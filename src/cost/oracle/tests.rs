// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use super::super::{NONE, fixed};
use super::*;
use crate::cost::Target;

// Independent enumeration over *serialized* trees. In particular this
// tries both packed layouts even when a split has exactly the same depth.
fn enumerate(symbols: &[u8], levels: usize) -> Vec<Vec<u8>> {
    if symbols.len() == 1 {
        return vec![vec![0, symbols[0]]];
    }
    if symbols.len() > 1 << levels {
        return vec![];
    }
    let mut all = Vec::new();
    if symbols.len() >= 4 && symbols.len().is_power_of_two() {
        for flag in [0, 16] {
            let mut wire = vec![flag + symbols.len().ilog2() as u8];
            wire.extend_from_slice(symbols);
            all.push(wire);
        }
    }
    for k in 1..symbols.len() {
        for left in enumerate(&symbols[..k], levels - 1) {
            for right in enumerate(&symbols[k..], levels - 1) {
                let mut wire = vec![1];
                wire.extend_from_slice(&left);
                wire.extend(right);
                all.push(wire);
            }
        }
    }
    all
}

fn cost(model: Model, tree: &PivcoTree, counts: &[u64; 256], rows: usize, pha: bool) -> Cost {
    let mut walk = Prices::new(model, tree, counts, tree.rank_to_sym(), rows, pha)
        .expect("valid test histogram")
        .walk;
    walk.add(0, Op::Block, rows, NONE, fixed(95));
    walk.visit(0, 0, rows);
    Cost {
        bytes: walk.cost.header_bytes + walk.cost.body_bytes,
        ns: walk.cost.decode_ns(),
    }
}

#[test]
fn every_frontier_point_matches_brute_force() -> crate::Result<()> {
    let alphabet = [203, 0, 42, 6, 170, 5, 18, 22];
    for n in 1..=8 {
        let order = &alphabet[..n];
        let mut counts = [0; 256];
        for (&s, w) in order.iter().zip([90000, 10000, 8000, 400, 200, 60, 2, 1]) {
            counts[usize::from(s)] = w;
        }
        for levels in [3, 7] {
            let all = enumerate(order, levels);
            let seed = PivcoTree::from_bytes(&all[0])?;
            for target in [Target::Neon, Target::Avx2, Target::Avx512] {
                let model = Model::new(target);
                for (rows, pha) in [(257, false), (16384, true)] {
                    let mut expected = std::collections::BTreeMap::new();
                    for wire in &all {
                        let c = cost(model, &PivcoTree::from_bytes(wire)?, &counts, rows, pha);
                        let entry = expected.entry(c.bytes).or_insert(f64::INFINITY);
                        *entry = entry.min(c.ns);
                    }
                    let prices = Prices::new(model, &seed, &counts, order, rows, pha)?;
                    let dp = Search {
                        order,
                        prices,
                        vertical: true,
                        pool: Vec::new(),
                    }
                    .solve(levels as u8);
                    let mut min_ns = f64::INFINITY;
                    expected.retain(|_, ns| {
                        if *ns < min_ns - 1e-8 {
                            min_ns = *ns;
                            true
                        } else {
                            false
                        }
                    });
                    for (size, ns) in expected {
                        assert!(
                            dp.iter()
                                .any(|(p, _)| p.bytes == size && (p.ns - ns).abs() < 1e-7)
                        );
                    }
                    let mut prev = None;
                    for (p, wire) in dp {
                        let tree = PivcoTree::from_bytes(&wire)?;
                        assert_eq!(tree.rank_to_sym(), order);
                        let c = cost(model, &tree, &counts, rows, pha);
                        assert_eq!(p.bytes, c.bytes);
                        assert!((p.ns - c.ns).abs() < 1e-7);
                        if let Some(Cost { bytes, ns }) = prev {
                            assert!(bytes < p.bytes && ns > p.ns);
                        }
                        prev = Some(p);
                    }
                }
            }
        }
    }
    Ok(())
}
