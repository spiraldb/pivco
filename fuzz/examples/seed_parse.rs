// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Writes a seed corpus for the `parse` target: valid byte containers, trees with block payloads,
//! and integer buffers, framed as `parse` reads them. Random bytes rarely get past a header, so
//! `parse` starts from these and mutates them.
//!
//! ```sh
//! cargo run --release --no-default-features --example seed_parse -- corpus/parse
//! ```

use arbitrary::Unstructured;
use pivco_fuzz::bytes::ValidBytes;
use pivco_fuzz::generate;
use pivco_fuzz::generate::FuzzMarkers;
use pivco_fuzz::generate::SplitMix64;
use pivco_fuzz::spec;

/// Seeds of each kind.
const SEEDS: u64 = 200;

fn main() {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).expect("usage: seed_parse <dir>"));
    std::fs::create_dir_all(&dir).expect("create corpus dir");
    let mut n = 0;
    let mut write = |kind: u8, body: &[u8]| {
        let mut data = vec![kind];
        data.extend_from_slice(body);
        std::fs::write(dir.join(format!("seed-{kind}-{n:04}")), data).expect("write seed");
        n += 1;
    };
    let entropy = |seed: u64, len: usize| -> Vec<u8> {
        let mut rng = SplitMix64::new(seed);
        (0..len).map(|_| rng.next_u64() as u8).collect()
    };

    // Byte containers from pivco's own encoder.
    let samples: [&[u8]; 4] = [b"", b"a", b"abracadabra", &[7u8; 300]];
    for s in samples {
        for opts in [
            pivco::ByteOptions::ph(),
            pivco::ByteOptions::pha(),
            pivco::ByteOptions::op_pha(),
        ] {
            for bs in [1, 3, 64] {
                let o = opts.with_block_size(bs).with_segment_blocks(1);
                write(0, &pivco::compress_bytes(s, o).expect("compress"));
            }
        }
    }
    for seed in 0..SEEDS {
        let raw = entropy(seed, 64);
        // Byte containers from the second writer, with every marker kind.
        if let Ok(Some(case)) = ValidBytes::arbitrary(&mut Unstructured::new(&raw))
            && case.container.len() < 4096
        {
            write(0, &case.container);
        }
        // A tree and one block payload.
        let mut u = Unstructured::new(&raw);
        let Ok(tree) = generate::tree(&mut u, 256) else {
            continue;
        };
        let Ok(mut markers) = FuzzMarkers::arbitrary(&mut u) else {
            continue;
        };
        let leaves = tree.leaves();
        let mut rng = SplitMix64::new(seed);
        let block_len = 1 + rng.below(200) as usize;
        let values: Vec<u8> = (0..block_len)
            .map(|_| leaves[rng.below(leaves.len() as u64) as usize])
            .collect();
        let mut wire = Vec::new();
        if spec::write_block(&tree, &values, &mut markers, &mut wire).is_ok() {
            let t = tree.to_bytes();
            let mut body = (t.len() as u32).to_le_bytes().to_vec();
            body.extend_from_slice(&t);
            body.extend_from_slice(&((block_len - 1) as u16).to_le_bytes());
            body.extend_from_slice(&(rng.below(block_len as u64) as u16).to_le_bytes());
            body.extend_from_slice(&wire);
            write(1, &body);
        }
        // Integer buffers.
        let Ok(tree) = generate::tree(&mut u, spec::POW2_SYMS) else {
            continue;
        };
        let leaves = tree.leaves();
        let len = rng.below(2_100) as usize;
        let values: Vec<u64> = (0..len)
            .map(|_| {
                let s = leaves[rng.below(leaves.len() as u64) as usize];
                spec::base_value(s) | (rng.next_u64() & ((1u64 << spec::extra_bits(s)) - 1))
            })
            .collect();
        if let Ok(b) = spec::IntBuffers::write(&tree, 10, &values, &mut markers) {
            let mut body = (b.tree.len() as u32).to_le_bytes().to_vec();
            body.extend_from_slice(&b.tree);
            body.extend_from_slice(&0u16.to_le_bytes());
            body.extend_from_slice(&b.last_block_len.to_le_bytes());
            for part in [&b.block_headers, &b.tree_payload] {
                body.extend_from_slice(&(part.len() as u32).to_le_bytes());
                body.extend_from_slice(part);
            }
            body.extend_from_slice(&rng.next_u64().to_le_bytes());
            body.extend_from_slice(&b.raw_bits);
            write(2, &body);
        }
    }
    println!("wrote {n} seeds");
}
