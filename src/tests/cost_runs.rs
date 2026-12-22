// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Reproducible block measurements. Running inside a test lets the AVX2 leg
//! cap the SIMD level the same way the codec's cross-level tests do.

use std::env;
use std::fs::File;
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::time::Instant;

use rand::rngs::StdRng;
use rand::{RngCore, SeedableRng};

use crate::cost::{Model, Target};
use crate::{ByteBlock, ByteDecoder, ByteEncoder, PivcoTree, histogram};

/// The cost model `name` and the highest SIMD level it describes on this host.
fn backend(name: &str) -> (Target, crate::simd::Level) {
    let target = match name {
        "avx2" => Target::Avx2,
        "avx512" => Target::Avx512,
        "neon" | "neon-sve" => {
            // Both use the NEON cost model. The second build allows LLVM
            // to use SVE in addition to the explicit NEON kernels.
            assert_eq!(cfg!(target_feature = "sve"), name == "neon-sve");
            Target::Neon
        }
        _ => panic!("Unknown cost target {name}"),
    };
    let levels = crate::simd::test_only::levels();
    let lvl = levels[..levels.len() - 1]
        .iter()
        .copied()
        .find(|&lvl| crate::simd::cost_target(lvl) == target)
        .unwrap_or_else(|| panic!("Unsupported cost target {name} on this host"));
    (target, lvl)
}

// Each group of 90 positions covers all widths, sizes and distributions.
// Seek directly to a position without generating the preceding inputs.
const SHAPES: [&str; 5] = ["flat", "split", "sparse", "skew", "runs"];

fn sample(seed: u64, position: u64, shape: &str, width: u8, n: usize) -> Vec<u8> {
    let mut rng = StdRng::seed_from_u64(seed.wrapping_add(position));
    let mut run = false;
    (0..n)
        .map(|i| {
            let bits = rng.next_u32();
            let right = match shape {
                "flat" => false,
                "split" => bits >> 30 == 0,
                "sparse" => bits >> 24 == 0,
                "skew" => bits >> 28 == 0,
                "runs" => {
                    if i % 64 == 0 {
                        run = bits >> 30 == 0;
                    }
                    run
                }
                _ => unreachable!(),
            };
            if right {
                248 + (bits as u8 & 7)
            } else {
                247 - (bits as u8 & ((1 << width) - 1))
            }
        })
        .collect()
}

fn measure(n: usize, mut run: impl FnMut()) -> f64 {
    // Warm the exact operation, then time at least one millisecond in
    // batches. Keep timer reads outside the inner loop.
    let batch = (1 << 20) / n;
    for _ in 0..batch {
        run();
    }
    let mut iterations = 0;
    let start = Instant::now();
    loop {
        for _ in 0..batch {
            run();
        }
        iterations += batch;
        let elapsed = start.elapsed();
        if elapsed.as_millis() >= 1 {
            return elapsed.as_secs_f64() * 1e9 / iterations as f64;
        }
    }
}

#[test]
#[ignore = "release timing sweep, see BENCHMARKING.md"]
fn sweep() -> Result<(), Box<dyn std::error::Error>> {
    let target = env::var("PIVCO_COST_TARGET")?;
    let (model_target, lvl) = backend(&target);
    crate::simd::test_only::with_level(lvl, || sweep_at(&target, &Model::new(model_target)))
}

#[expect(clippy::similar_names)]
fn sweep_at(target: &str, model: &Model) -> Result<(), Box<dyn std::error::Error>> {
    let seed = env::var("PIVCO_COST_SEED")
        .unwrap_or_else(|_| "210".into())
        .parse()?;
    let start: u64 = env::var("PIVCO_COST_START")
        .unwrap_or_else(|_| "0".into())
        .parse()?;
    let mut out = BufWriter::new(File::create(env::var("PIVCO_COST_OUTPUT")?)?);
    writeln!(
        out,
        "target,seed,position,shape,rows,width,layout,marker,bytes,estimated_bytes,encode_ns,estimated_encode_ns,decode_ns,estimated_decode_ns"
    )?;
    let mut layouts = [("horizontal", 0), ("vertical", 0x10)];
    if env::var_os("PIVCO_COST_REVERSE").is_some() {
        layouts.reverse();
    }
    let mut encoder = ByteEncoder::new();
    let mut decoder = ByteDecoder::new();
    let (mut headers, mut body) = (Vec::new(), Vec::new());
    for position in start..start.checked_add(90).ok_or("start too large")? {
        let width = 2 + (position % 6) as u8;
        let n = [8192, 16384, 32768][(position / 6 % 3) as usize];
        let shape = SHAPES[(position / 18 % 5) as usize];
        let data = sample(seed, position, shape, width, n);
        let counts = histogram(&data);
        let pha = !matches!(shape, "flat" | "split");
        let mut decoded = vec![0; n];
        for (layout, flag) in layouts {
            let mut wire = Vec::new();
            if shape != "flat" {
                wire.push(1);
            }
            wire.push(width | flag);
            wire.extend((0..1u8 << width).map(|rank| 247 - rank));
            if shape != "flat" {
                wire.push(3);
                wire.extend(248..=255);
            }
            let tree = PivcoTree::from_bytes(&wire)?;
            let cost = model.estimate(&tree, &counts, n, pha)?;
            let encode = measure(n, || {
                headers.clear();
                body.clear();
                encoder
                    .encode_block(&tree, black_box(&data), pha, &mut headers, &mut body)
                    .unwrap();
                black_box((&headers, &body));
            });
            let block = ByteBlock {
                headers: &headers,
                body: &body,
            };
            let decode = measure(n, || {
                decoder
                    .decode_block(&tree, black_box(block), n, &mut decoded)
                    .unwrap();
                black_box(&decoded);
            });
            assert_eq!(decoded, data);
            let bytes = headers.len() + body.len();
            if !pha {
                assert_eq!(bytes, cost.bytes());
            }
            let marker = headers.first().map_or_else(String::new, u8::to_string);
            writeln!(
                out,
                "{target},{seed},{position},{shape},{n},{width},{layout},{marker},{bytes},{},{encode:.2},{:.2},{decode:.2},{:.2}",
                cost.bytes(),
                cost.encode_ns(),
                cost.decode_ns()
            )?;
        }
    }
    out.flush()?;
    Ok(())
}
