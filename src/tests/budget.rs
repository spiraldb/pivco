// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use alloc::vec;
use alloc::vec::Vec;

use crate::budget::{budgeted_into_with, candidates};
use crate::cost::Target;
use crate::{
    BudgetChoice, ByteOptions, BytePredicate, BytesView, Error, FormatVersion, JointEffort,
    PivcoTreeMode, Result, ShallowDepth, SizeBudget, compress_bytes, compress_bytes_budgeted,
    compress_bytes_budgeted_into, decompress_bytes,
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

/// The two bitmap families with Huffman trees.
const BASES: [ByteOptions; 2] = [ByteOptions::ph(), ByteOptions::pha()];

/// Checks the round trip, the size bound, the family and that the output is a plain encoding.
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
    assert_eq!(choice.options.pha_enabled, base.pha_enabled, "{budget:?}");
    assert_eq!(choice.options.tree_mode, base.tree_mode, "{budget:?}");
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

/// The presets are untouched: the budgeted modes are opt-in.
#[test]
fn presets_are_unchanged() {
    let ph = ByteOptions {
        tree_mode: PivcoTreeMode::Huffman,
        pha_enabled: false,
        allow_flat: true,
        block_size: crate::DEFAULT_BYTE_BLOCK_SIZE,
        segment_blocks: (128 << 10) / crate::DEFAULT_BYTE_BLOCK_SIZE,
        max_depth: crate::MAX_CODE_LEN,
        joint_effort: JointEffort::Plain,
        sampled_histograms: false,
        version: FormatVersion::V1,
    };
    let pha = ByteOptions {
        pha_enabled: true,
        ..ph
    };
    let op_ph = ByteOptions {
        tree_mode: PivcoTreeMode::OrderPreserving,
        ..ph
    };
    assert_eq!(ByteOptions::ph(), ph);
    assert_eq!(ByteOptions::pha(), pha);
    assert_eq!(ByteOptions::default(), pha);
    assert_eq!(
        ByteOptions::fast(),
        ByteOptions {
            joint_effort: JointEffort::Fast,
            sampled_histograms: true,
            ..ph
        }
    );
    assert_eq!(ByteOptions::op_ph(), op_ph);
    assert_eq!(
        ByteOptions::op_pha(),
        ByteOptions {
            pha_enabled: true,
            ..op_ph
        }
    );
}

#[test]
fn candidates_keep_the_family() {
    for base in [ByteOptions::ph(), ByteOptions::pha(), ByteOptions::fast()] {
        let base = base.with_block_size(4096);
        let cands = candidates(base);
        let efforts: Vec<_> = cands.iter().map(|c| c.joint_effort).collect();
        assert_eq!(
            efforts,
            [
                JointEffort::Plain,
                JointEffort::Exact,
                JointEffort::Fast,
                JointEffort::Shallow(ShallowDepth::D3),
                JointEffort::Shallow(ShallowDepth::D2),
                JointEffort::Shallow(ShallowDepth::D0),
                JointEffort::Exact,
            ]
        );
        for (i, c) in cands.iter().enumerate() {
            assert_eq!(c.pha_enabled, base.pha_enabled);
            assert_eq!(c.tree_mode, base.tree_mode);
            assert_eq!(c.block_size, 4096);
            assert_eq!(c.sampled_histograms, i == 2);
            assert_eq!(c.segment_blocks == 0, i == 6);
        }
    }
    for base in [ByteOptions::op_ph(), ByteOptions::op_pha()] {
        assert_eq!(candidates(base), [base]);
    }
}

#[test]
#[cfg_attr(miri, ignore = "too slow under Miri")]
fn budgets_bound_size_and_nest() -> Result<()> {
    for base in BASES {
        for input in inputs() {
            for block in [1024, 16 << 10, 32 << 10] {
                let base = base.with_block_size(block);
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
    }
    Ok(())
}

#[test]
#[cfg_attr(miri, ignore = "too slow under Miri")]
fn budget_keeps_the_base_family() -> Result<()> {
    let bases = [
        ByteOptions::ph(),
        ByteOptions::pha(),
        ByteOptions::fast(),
        ByteOptions::op_ph(),
        ByteOptions::op_pha(),
    ];
    for base in bases {
        let base = base.with_block_size(4096);
        for input in inputs() {
            let min = smallest(&input, base)?;
            for budget in SizeBudget::ALL {
                check(&input, base, budget, Target::Avx2, min)?;
            }
        }
    }
    Ok(())
}

#[test]
#[cfg_attr(miri, ignore = "too slow under Miri")]
fn budget_keeps_order_preserving_trees() -> Result<()> {
    let input = geometric_enum(48 << 10);
    for base in [ByteOptions::op_ph(), ByteOptions::op_pha()] {
        let base = base.with_block_size(4096);
        let min = smallest(&input, base)?;
        for budget in SizeBudget::ALL {
            let choice = check(&input, base, budget, Target::Avx2, min)?;
            assert_eq!(choice.candidates, 1);
            assert_eq!(choice.options, base);
            let out = compress_bytes(&input, choice.options)?;
            let mut trees = Vec::new();
            let view = BytesView::parse(&out, &mut trees)?;
            let mask = view.evaluate_predicate(BytePredicate::Lt(3))?;
            for (i, &b) in input.iter().enumerate() {
                assert_eq!(mask[i / 8] >> (i % 8) & 1 == 1, b < 3, "row {i}");
            }
        }
    }
    Ok(())
}

#[test]
fn budget_counts_identical_streams_and_keeps_first_options() -> Result<()> {
    let input = [42; 512];
    for base in BASES {
        let cands = candidates(base);
        let expected = compress_bytes(&input, cands[0])?;
        let mut out = Vec::new();
        let choice = budgeted_into_with(
            &input,
            base,
            SizeBudget::Regular,
            Target::Neon,
            &mut out,
            |_, buf| {
                assert_eq!(buf.as_slice(), []);
                buf.extend_from_slice(&expected);
                Ok(())
            },
        )?;
        assert_eq!(choice.candidates, cands.len());
        assert_eq!(choice.options, cands[0]);
        // Even a single surviving stream must report its actual score.
        let mut trees = Vec::new();
        let view = BytesView::parse(&out, &mut trees)?;
        let estimate = crate::cost::Model::new(Target::Neon).estimate(
            view.tree(),
            &crate::histogram(&input),
            input.len(),
            base.pha_enabled,
        )?;
        assert_eq!(
            choice.model_decode_ns.to_bits(),
            estimate.decode_ns().to_bits()
        );
        assert_eq!(out, expected);
    }
    Ok(())
}

#[test]
fn budget_reuses_scratch_after_a_partial_encode() -> Result<()> {
    let mut input = [0, 1].repeat(2048);
    input.extend([2, 3].repeat(2048));
    let base = ByteOptions::ph()
        .with_block_size(4096)
        .with_segment_blocks(1);
    let cands = candidates(base);
    // One tree spans four symbols. The two local trees each need only one bit.
    let large = compress_bytes(&input, base.with_segment_blocks(0))?;
    let small = compress_bytes(&input, cands[2])?;
    assert!(large.len() > SizeBudget::XSmall.limit(small.len()));
    let mut out = vec![42];
    let choice = budgeted_into_with(
        &input,
        base,
        SizeBudget::XSmall,
        Target::Neon,
        &mut out,
        |opts, buf| {
            if opts == cands[1] {
                buf.extend_from_slice(&large[..8]);
                return Err(Error::new("partial encode"));
            }
            buf.extend_from_slice(if opts == cands[0] { &large } else { &small });
            Ok(())
        },
    )?;
    assert_eq!(choice.candidates, cands.len() - 1);
    assert_eq!(choice.options, cands[2]);
    assert_eq!(choice.smallest_bytes, small.len());
    assert_eq!(out[0], 42);
    assert_eq!(out[1..], small);
    Ok(())
}

#[test]
fn budget_skips_candidates_that_fail() -> Result<()> {
    let input = text(if cfg!(miri) { 3000 } else { 20 << 10 });
    for base in BASES {
        let base = base.with_block_size(4096);
        let encode = |opts: ByteOptions, buf: &mut Vec<u8>| {
            assert_eq!(buf.as_slice(), []);
            if opts.joint_effort == JointEffort::Exact {
                buf.push(0);
                return Err(Error::new("refused"));
            }
            buf.extend(compress_bytes(&input, opts)?);
            Ok(())
        };
        let mut out = vec![1];
        let choice = budgeted_into_with(
            &input,
            base,
            SizeBudget::Fast,
            Target::Avx2,
            &mut out,
            encode,
        )?;
        assert_eq!(choice.candidates, 5);
        assert_ne!(choice.options.joint_effort, JointEffort::Exact);
        assert_eq!(out[1..], compress_bytes(&input, choice.options)?);

        // The first candidate must encode; when it does not, `out` is left as it was.
        for input in [&input[..], &[]] {
            let refuse = |_: ByteOptions, buf: &mut Vec<u8>| {
                buf.push(0);
                Err(Error::new("refused"))
            };
            let mut out = vec![1];
            let err = budgeted_into_with(
                input,
                base,
                SizeBudget::Fast,
                Target::Avx2,
                &mut out,
                refuse,
            );
            assert!(err.is_err());
            assert_eq!(out, [1]);
        }
    }
    Ok(())
}

#[test]
#[cfg_attr(miri, ignore = "too slow under Miri")]
fn budget_appends_and_matches_runtime_target() -> Result<()> {
    let input = text(20 << 10);
    for base in BASES {
        let base = base.with_block_size(4096);
        let mut out = vec![1, 2, 3];
        let target = Target::detect();
        let choice =
            compress_bytes_budgeted_into(&input, base, SizeBudget::Small, target, &mut out)?;
        assert_eq!(&out[..3], [1, 2, 3]);
        assert_eq!(out.len(), 3 + choice.bytes);
        assert_eq!(
            out[3..],
            compress_bytes_budgeted(&input, base, SizeBudget::Small)?
        );
        // An invalid block size fails without touching `out`.
        let bad = base.with_block_size(usize::MAX);
        let err =
            compress_bytes_budgeted_into(&input, bad, SizeBudget::Small, Target::Avx2, &mut out);
        assert!(err.is_err());
        assert_eq!(out.len(), 3 + choice.bytes);
    }
    Ok(())
}

/// Checks every corpus column: `cargo test --release --lib --features std budget -- --ignored`.
#[cfg(feature = "std")]
#[test]
#[ignore = "slow: encodes every corpus column seven times per base and block size"]
#[expect(
    clippy::use_debug,
    reason = "the local corpus report names each budget and effort"
)]
fn budget_corpus() -> Result<()> {
    extern crate std;
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".bench-data/bytes");
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Ok(());
    };
    let mut paths: Vec<_> = entries.map(|e| e.unwrap().path()).collect();
    paths.sort();
    let target = Target::detect();
    for path in paths {
        let input = std::fs::read(&path).unwrap();
        for base in BASES {
            for block in [16 << 10, 32 << 10] {
                let base = base.with_block_size(block);
                let min = smallest(&input, base)?;
                for budget in SizeBudget::ALL {
                    let choice = check(&input, base, budget, target, min)?;
                    std::eprintln!(
                        "{} pha={} {block} {budget:?}: {:.4} of min, {:?}",
                        path.display(),
                        base.pha_enabled,
                        choice.bytes as f64 / min.max(1) as f64,
                        choice.options.joint_effort,
                    );
                }
            }
        }
    }
    Ok(())
}
