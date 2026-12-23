// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use super::super::{NONE, fixed};
use super::*;
use crate::cost::{OpScale, Target};

#[test]
fn skipping_dominated_pairs_preserves_the_first_tree_on_ties() {
    // Equal sums along each diagonal give several distinct trees at one
    // price. Sweep an incumbent through every prefix of dominated rows.
    let pool: Vec<_> = (0..12)
        .map(|id| {
            let bytes = id % 6;
            Point {
                cost: Cost {
                    bytes,
                    ns: (5 - bytes) as f64,
                },
                node: Node::Leaf(id as u8),
            }
        })
        .collect();
    let left = Span { start: 0, end: 6 };
    let right = Span { start: 6, end: 12 };
    let local = Cost { bytes: 1, ns: 1.5 };
    for bound in 0..=12 {
        let mut actual = Frontier::default();
        let mut expected = Frontier::default();
        let incumbent = Cost {
            bytes: 0,
            ns: f64::from(bound) + 0.5,
        };
        actual.insert(incumbent, Node::Leaf(0));
        expected.insert(incumbent, Node::Leaf(0));
        actual.combine(left, right, local, &pool);
        for i in left.start..left.end {
            for j in right.start..right.end {
                expected.insert(local + pool[i].cost + pool[j].cost, Node::Split(i, j));
            }
        }
        let key = |p: &Point| {
            let split = match p.node {
                Node::Split(i, j) => Some((i, j)),
                _ => None,
            };
            (p.cost.bytes, p.cost.ns.to_bits(), split)
        };
        assert!(
            actual.0.iter().map(key).eq(expected.0.iter().map(key)),
            "bound={bound}"
        );
    }
}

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
    let prices = Prices::new(model, tree, counts, tree.rank_to_sym(), rows, pha)
        .expect("valid test histogram");
    let mut walk = prices.walk;
    walk.add(0, Op::Block, rows, NONE, fixed(95));
    walk.visit(
        0,
        0,
        rows,
        &super::super::Source::Projected {
            prefix: &prices.prefix,
            pha,
        },
    )
    .unwrap();
    Cost {
        bytes: walk.cost.header_bytes + walk.cost.body_bytes,
        ns: walk.cost.decode_ns(),
    }
}

// Scales large enough to move the frontier.
fn skewed(target: Target) -> Model {
    let scale = |op, decode| OpScale {
        op,
        encode: 1.0,
        decode,
    };
    Model::new(target)
        .with_scales(&[
            scale(Op::TwoVectors, 4.0),
            scale(Op::Rans, 0.25),
            scale(Op::Flat(2), 3.0),
            scale(Op::Vertical(2), 0.5),
            scale(Op::Fill, 2.0),
        ])
        .expect("valid scales")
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
                for (model, (rows, pha)) in [Model::new(target), skewed(target)]
                    .into_iter()
                    .flat_map(|m| [(m, (257, false)), (m, (16384, true))])
                {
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

#[test]
fn a_scale_moves_search_prices_like_estimates() -> crate::Result<()> {
    let order = [203, 0, 42, 6, 170, 5, 18, 22, 7, 9, 11];
    let mut counts = [0; 256];
    for (&s, w) in order
        .iter()
        .zip([9000, 7000, 5000, 900, 800, 600, 300, 200, 90, 40, 30])
    {
        counts[usize::from(s)] = w;
    }
    let ops = [
        Op::Node,
        Op::Fill,
        Op::Pair,
        Op::OneVector,
        Op::TwoVectors,
        Op::SparseMerge,
        Op::RawBitmap,
        Op::Sparse,
        Op::Rans,
        Op::Flat(2),
        Op::Flat(3),
        Op::Vertical(2),
        Op::Tail,
    ];
    let mut moved = 0;
    for target in [Target::Neon, Target::Avx2, Target::Avx512] {
        let base = Model::new(target);
        for (rows, pha) in [(4099, false), (16384, true)] {
            let leaf = PivcoTree::from_bytes(&[0, 0])?;
            let seed = &search(base, &leaf, &counts, &order, rows, pha, false)?[0].tree;
            let fitted = search(base, seed, &counts, &order, rows, pha, true)?;
            for op in ops {
                let model = base.with_scales(&[OpScale {
                    op,
                    encode: 1.0,
                    decode: 2.5,
                }])?;
                let found = search(model, seed, &counts, &order, rows, pha, true)?;
                let before: Vec<_> = fitted
                    .iter()
                    .map(|c| (c.bytes, c.decode_ns.to_bits()))
                    .collect();
                let after: Vec<_> = found
                    .iter()
                    .map(|c| (c.bytes, c.decode_ns.to_bits()))
                    .collect();
                moved += usize::from(before != after);
                for c in found.iter().chain(&fitted) {
                    let unscaled = base.estimate(&c.tree, &counts, rows, pha)?;
                    let scaled = model.estimate(&c.tree, &counts, rows, pha)?;
                    let own: f64 = unscaled
                        .steps
                        .iter()
                        .filter(|s| s.op == op)
                        .map(|s| s.decode.ns)
                        .sum();
                    let delta = scaled.decode_ns() - unscaled.decode_ns();
                    assert!((delta - 1.5 * own).abs() < 1e-6);
                    let priced = cost(model, &c.tree, &counts, rows, pha).ns
                        - cost(base, &c.tree, &counts, rows, pha).ns;
                    assert!((priced - delta).abs() < 1e-6);
                }
                for c in &found {
                    let scaled = model.estimate(&c.tree, &counts, rows, pha)?;
                    assert!((c.decode_ns - scaled.decode_ns()).abs() < 1e-6);
                }
            }
        }
    }
    assert!(moved > 0);
    Ok(())
}

#[test]
fn raw_decode_ns_checks_the_block_length() -> crate::Result<()> {
    for target in [Target::Neon, Target::Avx2, Target::Avx512] {
        let model = Model::new(target);
        for rows in [0, crate::MAX_BYTE_BLOCK_SIZE + 1, usize::MAX] {
            assert!(raw_decode_ns(model, rows).is_err());
        }
        for rows in [1, 4096, crate::MAX_BYTE_BLOCK_SIZE] {
            assert_eq!(
                raw_decode_ns(model, rows)?.to_bits(),
                model.raw_decode_ns(rows).to_bits()
            );
        }
    }
    Ok(())
}
