// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Standalone probe of the production x86 kernels, without exposing library internals.
//! Run from the repository root:
//! `rustc --edition=2024 -O scripts/bench-x86-kernels.rs -o target/bench-x86-kernels`
//! `taskset -c 4 target/bench-x86-kernels [.bench-data/bytes/silesia.dickens]`
//!
//! The 256-bit VBMI2 partition is an experiment; the other SIMD kernels come from `src/`.
//! Inputs and output buffers are black-boxed; correctness is checked outside timing.

#![allow(dead_code, unused_imports, unused_macros)]

extern crate alloc;

#[path = "../src/error.rs"]
mod error;
pub use error::Error;
#[path = "../src/simd/mod.rs"]
mod simd;
// The kernels' pub(super) imports resolve here, letting this standalone executable call
// them directly without changing the library's visibility or runtime dispatch.
use simd::*;
#[path = "../src/simd/x86.rs"]
mod x86;
#[path = "../src/simd/x86_512.rs"]
mod x86_512;

use std::hint::black_box;
use std::time::Instant;

fn time(name: &str, mut f: impl FnMut()) {
    let iters: usize = std::env::var("PIVCO_KERNEL_ITERS").map_or(1000, |v| {
        v.parse().expect("PIVCO_KERNEL_ITERS must be positive")
    });
    assert!(iters > 0);
    for _ in 0..100 {
        f();
    }
    let mut samples = [0.0; 11];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..iters {
            f();
        }
        *sample = start.elapsed().as_nanos() as f64 / iters as f64;
    }
    samples.sort_by(f64::total_cmp);
    println!("{name}\t{:.1}", samples[5]);
}

fn partition_scalar(src: &[u8], bm: &mut [u8], left: &mut [u8], right: &mut [u8]) -> usize {
    bm.fill(0);
    let (mut lc, mut rc) = (0, 0);
    for (i, &v) in src.iter().enumerate() {
        if v >= 128 {
            bm[i / 8] |= 1 << (i % 8);
            right[rc] = v;
            rc += 1;
        } else {
            left[lc] = v;
            lc += 1;
        }
    }
    rc
}

/// A 32-byte VBMI2 experiment, with the same trailing slack as the production kernel.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,popcnt")]
unsafe fn partition_vbmi2_256(
    src: &[u8],
    bm: &mut [u8],
    left: &mut [u8],
    right: &mut [u8],
) -> usize {
    use std::arch::x86_64::*;
    assert!(src.len().is_multiple_of(32));
    let pivot = _mm256_set1_epi8(128u8 as i8);
    let (mut lc, mut rc) = (0, 0);
    for i in (0..src.len()).step_by(32) {
        // SAFETY: Complete input vectors and bitmap words are in bounds. Both outputs hold
        // src.len() + 64 bytes, leaving room for the full-width overlapping stores.
        unsafe {
            let v = _mm256_loadu_si256(src.as_ptr().add(i).cast());
            let m = _mm256_cmpge_epu8_mask(v, pivot);
            bm.as_mut_ptr().add(i / 8).cast::<u32>().write_unaligned(m);
            _mm256_storeu_si256(
                left.as_mut_ptr().add(lc).cast(),
                _mm256_maskz_compress_epi8(!m, v),
            );
            _mm256_storeu_si256(
                right.as_mut_ptr().add(rc).cast(),
                _mm256_maskz_compress_epi8(m, v),
            );
            rc += m.count_ones() as usize;
            lc += 32 - m.count_ones() as usize;
        }
    }
    rc
}

fn main() {
    let features = x86::features();
    let mut state = 0x51C0_1234_5678_9ABCu64;
    let random: Vec<u8> = (0..65_536)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u8
        })
        .collect();
    let data = std::env::args().nth(1).map_or_else(
        || random.clone(),
        |path| std::fs::read(path).expect("read histogram input"),
    );
    let data = &data[..data.len().min(24_576)];
    println!("kernel\tns_per_call");
    if features.avx512_hist {
        let mut counts = [0u64; 256];
        let mut expected = [0u64; 256];
        for &b in data {
            expected[usize::from(b)] += 1;
        }
        let mut scratch = vec![std::mem::MaybeUninit::<u8>::uninit(); x86_512::HIST_SCRATCH_BYTES];
        // SAFETY: CPUID checked the complete feature set; scratch has the required capacity.
        unsafe { x86_512::histogram_avx512(data, &mut counts, &mut scratch) };
        assert_eq!(counts, expected);
        time("histogram/gfni_bitalg_512", || {
            unsafe { x86_512::histogram_avx512(black_box(data), &mut counts, &mut scratch) };
            black_box(&counts);
        });
    }
    for len in [64usize, 256, 1024, 4096] {
        let src = &random[..len];
        let mut bm = vec![0; len.div_ceil(8)];
        let mut left = vec![0; len + 64];
        let mut right = vec![0; len + 64];
        let mut run = |tier: &str, check: bool| {
            // SAFETY: The caller selects each tier only after runtime feature detection;
            // input, bitmap, and output bounds match the kernels' contracts.
            let rc = unsafe {
                match tier {
                    "avx512" => x86_512::partition_ranks_sides_avx512::<true, true>(
                        black_box(src).as_ptr(),
                        len,
                        128,
                        &mut bm,
                        left.as_mut_ptr(),
                        right.as_mut_ptr(),
                    ),
                    "vbmi2_256" => {
                        partition_vbmi2_256(black_box(src), &mut bm, &mut left, &mut right)
                    }
                    "avx2" => x86::partition_ranks_avx2::<true, true>(
                        black_box(src).as_ptr(),
                        len,
                        128,
                        &mut bm,
                        left.as_mut_ptr(),
                        right.as_mut_ptr(),
                    ),
                    _ => partition_scalar(black_box(src), &mut bm, &mut left, &mut right),
                }
            };
            if check {
                let expected_left: Vec<u8> = src.iter().copied().filter(|&b| b < 128).collect();
                let expected_right: Vec<u8> = src.iter().copied().filter(|&b| b >= 128).collect();
                assert_eq!(rc, expected_right.len());
                assert_eq!(&left[..len - rc], expected_left);
                assert_eq!(&right[..rc], expected_right);
                for (i, &v) in src.iter().enumerate() {
                    assert_eq!((bm[i / 8] >> (i % 8)) & 1, u8::from(v >= 128));
                }
            }
            black_box((&bm, &left, &right));
            rc
        };
        for tier in ["scalar", "avx2", "vbmi2_256", "avx512"] {
            if tier == "avx2" && !(features.avx2 && features.popcnt)
                || (tier == "avx512" || tier == "vbmi2_256") && !features.avx512
            {
                continue;
            }
            assert_eq!(run(tier, true), src.iter().filter(|&&b| b >= 128).count());
            time(&format!("partition/{tier}/{len}"), || {
                black_box(run(tier, false));
            });
        }
    }
}
