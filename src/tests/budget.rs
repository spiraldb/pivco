// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use alloc::vec;
use alloc::vec::Vec;

use crate::budget::candidates;
use crate::cost::Target;
use crate::{
    BudgetChoice, ByteOptions, BytePredicate, BytesView, PivcoTreeMode, Result, SizeBudget,
    compress_bytes, compress_bytes_budgeted, compress_bytes_budgeted_into, decompress_bytes,
};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }
}

fn skewed_flag(len: usize) -> Vec<u8> {
    let mut r = Lcg(1);
    (0..len)
        .map(|_| if r.next().is_multiple_of(100) { 7 } else { 0 })
        .collect()
}

fn geometric_enum(len: usize) -> Vec<u8> {
    let mut r = Lcg(2);
    (0..len)
        .map(|_| {
            let mut s = 0u8;
            while s < 40 && !r.next().is_multiple_of(3) {
                s += 1;
            }
            s
        })
        .collect()
}

fn text(len: usize) -> Vec<u8> {
    let para = b"It was the best of times, it was the worst of times, it was the age of wisdom, \
        it was the age of foolishness, it was the epoch of belief, it was the epoch of incredulity. ";
    let mut r = Lcg(3);
    (0..len)
        .map(|i| {
            let b = para[i % para.len()];
            if r.next().is_multiple_of(17) {
                b'a' + (r.next() % 26) as u8
            } else {
                b
            }
        })
        .collect()
}

fn uniform(len: usize) -> Vec<u8> {
    let mut r = Lcg(4);
    (0..len).map(|_| r.next() as u8).collect()
}

fn inputs() -> Vec<Vec<u8>> {
    let mut mixed = geometric_enum(40 << 10);
    mixed.extend(uniform(24 << 10));
    mixed.extend(text(40 << 10));
    vec![
        Vec::new(),
        vec![42],
        vec![9; 48 << 10],
        skewed_flag(64 << 10),
        geometric_enum(64 << 10),
        text(80 << 10),
        uniform(40 << 10),
        mixed,
    ]
}

/// Checks the round trip, the size bound and that the output is a plain encoding.
fn check(
    input: &[u8],
    base: ByteOptions,
    budget: SizeBudget,
    target: Target,
    smallest: usize,
) -> Result<BudgetChoice> {
    let mut out = Vec::new();
    let choice = compress_bytes_budgeted_into(input, base, budget, target, &mut out)?;
    assert_eq!(decompress_bytes(&out)?, input);
    assert_eq!(choice.bytes, out.len());
    assert_eq!(choice.smallest_bytes, smallest);
    assert!(out.len() <= budget.limit(smallest), "{budget:?} {target:?}");
    assert_eq!(out, compress_bytes(input, choice.options)?);
    Ok(choice)
}

fn smallest(input: &[u8], base: ByteOptions) -> Result<usize> {
    let mut min = usize::MAX;
    for c in candidates(base) {
        min = min.min(compress_bytes(input, c)?.len());
    }
    Ok(min)
}

#[test]
fn limits() {
    let pct: Vec<_> = SizeBudget::ALL.iter().map(|b| b.limit(1000)).collect();
    assert_eq!(pct, [1010, 1050, 1200, 1500]);
    assert_eq!(SizeBudget::XSmall.limit(99), 99);
    assert_eq!(SizeBudget::Fast.limit(0), 0);
    let big = usize::MAX / 2;
    assert_eq!(SizeBudget::XSmall.limit(big), big + big / 100);
    assert_eq!(SizeBudget::Fast.limit(usize::MAX), usize::MAX);
    for w in SizeBudget::ALL.windows(2) {
        assert!(w[0].limit(12_345) <= w[1].limit(12_345));
    }
}

#[test]
fn budgets_bound_size_and_nest() -> Result<()> {
    for input in inputs() {
        for block in [1024, 16 << 10, 32 << 10] {
            let base = ByteOptions::pha().with_block_size(block);
            let min = smallest(&input, base)?;
            let targets: &[Target] = if block == 16 << 10 {
                &[Target::Avx512, Target::Avx2, Target::Neon]
            } else {
                &[Target::Avx512]
            };
            for &target in targets {
                let mut prev: Option<BudgetChoice> = None;
                for budget in SizeBudget::ALL {
                    let choice = check(&input, base, budget, target, min)?;
                    assert_eq!(choice.options.block_size, block);
                    if let Some(p) = prev {
                        assert!(choice.model_decode_ns <= p.model_decode_ns * 1.02 + 1e-9);
                    }
                    prev = Some(choice);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn budget_keeps_order_preserving_trees() -> Result<()> {
    let input = geometric_enum(48 << 10);
    let base = ByteOptions::op_ph().with_block_size(4096);
    assert_eq!(candidates(base).len(), 2);
    let min = smallest(&input, base)?;
    for budget in SizeBudget::ALL {
        let choice = check(&input, base, budget, Target::Avx2, min)?;
        assert_eq!(choice.options.tree_mode, PivcoTreeMode::OrderPreserving);
        let out = compress_bytes(&input, choice.options)?;
        let mut trees = Vec::new();
        let mask = BytesView::parse(&out, &mut trees)?.evaluate_predicate(BytePredicate::Lt(3))?;
        for (i, &b) in input.iter().enumerate() {
            assert_eq!(mask[i / 8] >> (i % 8) & 1 == 1, b < 3, "row {i}");
        }
    }
    Ok(())
}

#[test]
fn budget_appends_and_matches_runtime_target() -> Result<()> {
    let input = text(20 << 10);
    let base = ByteOptions::pha().with_block_size(4096);
    let mut out = vec![1, 2, 3];
    #[cfg(feature = "std")]
    let target = Target::detect();
    #[cfg(not(feature = "std"))]
    let target = Target::for_build();
    let choice = compress_bytes_budgeted_into(&input, base, SizeBudget::Small, target, &mut out)?;
    assert_eq!(&out[..3], [1, 2, 3]);
    assert_eq!(out.len(), 3 + choice.bytes);
    assert_eq!(
        out[3..],
        compress_bytes_budgeted(&input, base, SizeBudget::Small)?
    );
    // An invalid block size fails without touching `out`.
    let bad = base.with_block_size(usize::MAX);
    let err = compress_bytes_budgeted_into(&input, bad, SizeBudget::Small, Target::Avx2, &mut out);
    assert!(err.is_err());
    assert_eq!(out.len(), 3 + choice.bytes);
    Ok(())
}

/// Checks every corpus column: `cargo test --release --lib --features std budget -- --ignored`.
#[cfg(feature = "std")]
#[test]
#[ignore = "slow: encodes every corpus column twelve times per budget"]
fn budget_corpus() -> Result<()> {
    extern crate std;
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".bench-data/bytes");
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Ok(());
    };
    let mut paths: Vec<_> = entries.map(|e| e.unwrap().path()).collect();
    paths.sort();
    for path in paths {
        let input = std::fs::read(&path).unwrap();
        for block in [16 << 10, 32 << 10] {
            let base = ByteOptions::pha().with_block_size(block);
            let min = smallest(&input, base)?;
            for budget in SizeBudget::ALL {
                let choice = check(&input, base, budget, Target::Avx512, min)?;
                std::eprintln!(
                    "{} {block} {budget:?}: {:.4} of min, {:?}",
                    path.display(),
                    choice.bytes as f64 / min.max(1) as f64,
                    choice.options.joint_effort,
                );
            }
        }
    }
    Ok(())
}
