// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;

use super::with_each_simd_level;
use crate::BitmapMarker;
use crate::Result;
use crate::bitmap_rans::BM_PROB_SCALE;
use crate::bitmap_rans::compute_bernoulli_freqs;
use crate::bitmap_rans::decode_static_byte_rans;
use crate::bitmap_rans::encode_static_byte_rans_into;
use crate::bitmap_rans::write_node_bitmap;

/// Encodes `bm` (`len` bits) as a byte-rANS payload: initial states, then words in read order.
fn byte_rans_payload(bm: &[u8], len: usize, xor_flip: bool, table_idx: usize) -> Vec<u8> {
    let mut words_rev = Vec::new();
    let states = encode_static_byte_rans_into(bm, len, xor_flip, table_idx, &mut words_rev);
    let mut payload: Vec<u8> = states.iter().flat_map(|s| s.to_le_bytes()).collect();
    payload.extend(words_rev.iter().rev().flat_map(|w| w.to_le_bytes()));
    payload
}

#[test]
fn test_static_bernoulli_table_invariants() {
    for p_num in 1u64..=16 {
        let freqs = compute_bernoulli_freqs(p_num);
        let sum: u32 = freqs.iter().map(|&f| u32::from(f)).sum();
        assert_eq!(sum, BM_PROB_SCALE, "p_num={p_num}");
        assert!(freqs.iter().all(|&f| f >= 1), "p_num={p_num}");
        // 0x00 has 0 ones and 0xFF has 8 ones; since p_num <= 16 < 32, f(0x00) > f(0xFF).
        assert!(freqs[0x00] > freqs[0xFF], "p_num={p_num}");
    }
}

#[test]
fn test_sparse_zero_count_is_rejected_by_read_and_skip() {
    for marker in [3, 4] {
        let hdr = [marker, 0, 0];
        assert!(
            crate::bitmap_rans::NodeBitmap::read(&hdr, &mut 0, &[], &mut 0, 1024, true, &mut [],)
                .is_err()
        );
        assert!(
            crate::bitmap_rans::skip_node_bitmap(&hdr, &mut 0, &[], &mut 0, 1024, true,).is_err()
        );
    }
}

#[test]
fn test_byte_rans_decode_matches_across_simd_levels() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0xB17E_2A45);
    for (len, minor_pct, table_idx, xor_flip) in [
        (8usize, 10u32, 5usize, false),
        (257, 20, 12, true),
        (1000, 3, 1, false),
        (4096, 10, 6, false),
        (4096, 30, 15, true),
        (4093, 1, 0, false),
    ] {
        let bits: Vec<bool> = (0..len)
            .map(|_| (rng.random_range(0..100u32) < minor_pct) != xor_flip)
            .collect();
        let mut bm = vec![0u8; len.div_ceil(8)];
        for (i, _) in bits.iter().enumerate().filter(|&(_, &b)| b) {
            bm[i >> 3] |= 1 << (i & 7);
        }
        let payload = byte_rans_payload(&bm, len, xor_flip, table_idx);
        let mut truncated = payload.clone();
        truncated.truncate(payload.len() - 2);
        let mut corrupt = payload.clone();
        let mid = usize::midpoint(payload.len(), 128).min(payload.len() - 1);
        corrupt[mid] ^= 0x5A;

        let decode = |payload: &[u8]| -> Result<Vec<u8>> {
            let mut out = vec![MaybeUninit::uninit(); bm.len()];
            Ok(decode_static_byte_rans(payload, len, xor_flip, table_idx, &mut out)?.to_vec())
        };
        let simd = (
            decode(&payload)?,
            decode(&truncated).ok(),
            decode(&corrupt).ok(),
        );
        assert_eq!(simd.0, bm, "len={len}");
        assert!(simd.1.is_none(), "len={len}: truncated stream decoded");
        with_each_simd_level(|| {
            let level = (
                decode(&payload)?,
                decode(&truncated).ok(),
                decode(&corrupt).ok(),
            );
            assert_eq!(level, simd, "len={len}");
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn test_byte_rans_encode_is_identical_at_every_simd_level() {
    let mut rng = StdRng::seed_from_u64(0x7261_6e73);
    let mut cases = Vec::new();
    for len in [1usize, 7, 8, 9, 255, 256, 257, 1000, 4096, 32_768] {
        for density in [2u32, 10, 30] {
            let nbytes = len.div_ceil(8);
            let bm: Vec<u8> = (0..nbytes)
                .map(|_| {
                    (0..8).fold(0u8, |b, i| {
                        b | (u8::from(rng.random_range(0..100) < density) << i)
                    })
                })
                .collect();
            for xor_flip in [false, true] {
                for table_idx in [0usize, 5, 15] {
                    cases.push((bm.clone(), len, xor_flip, table_idx));
                }
            }
        }
    }
    let run = || {
        cases
            .iter()
            .map(|(bm, len, xor_flip, table_idx)| {
                let mut words = Vec::new();
                let states =
                    encode_static_byte_rans_into(bm, *len, *xor_flip, *table_idx, &mut words);
                (states, words)
            })
            .collect::<Vec<_>>()
    };
    let simd = run();
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        crate::simd::test_only::set_avx512_disabled(true);
        let scalar = run();
        crate::simd::test_only::set_avx512_disabled(false);
        assert!(simd == scalar, "SIMD and scalar byte-rANS encoders differ");
    }
    #[cfg(all(target_arch = "aarch64", feature = "std"))]
    {
        crate::simd::test_only::set_neon_disabled(true);
        let scalar = run();
        crate::simd::test_only::set_neon_disabled(false);
        assert!(simd == scalar, "NEON and scalar byte-rANS encoders differ");
    }
    // The encoder must actually emit words for the comparison to cover renormalization.
    assert!(simd.iter().any(|(_, words)| words.len() > 64));
}

#[test]
fn test_byte_rans_all_16_tables_and_xor_flip_bit_exact() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0x321A_4E55);
    for table_idx in 0..16usize {
        for xor_flip in [false, true] {
            for len in [8usize, 255, 256, 257, 512, 1_024, 4_096] {
                let nbytes = len.div_ceil(8);
                let mut bm = vec![0u8; nbytes];
                // Mix dense bursts (forcing multi-word renormalization), zero runs, and random bits.
                for (bi, slot) in bm.iter_mut().enumerate() {
                    let raw = if bi % 19 == 0 {
                        0xFFu8
                    } else if bi % 5 == 0 {
                        0x00u8
                    } else {
                        (0..8).fold(0u8, |acc, bit| {
                            acc | (u8::from(rng.random_range(0..100u32) < 12) << bit)
                        })
                    };
                    *slot = if xor_flip { !raw } else { raw };
                }
                let rem = len & 7;
                if rem != 0 {
                    bm[nbytes - 1] &= (1u8 << rem) - 1;
                }

                let payload = byte_rans_payload(&bm, len, xor_flip, table_idx);
                with_each_simd_level(|| {
                    let mut out = vec![MaybeUninit::uninit(); nbytes];
                    let decoded =
                        decode_static_byte_rans(&payload, len, xor_flip, table_idx, &mut out)?
                            .to_vec();
                    assert_eq!(
                        decoded, bm,
                        "mismatch for table={table_idx}, xor_flip={xor_flip}, len={len}"
                    );
                    Ok(())
                })?;
            }
        }
    }
    Ok(())
}

/// Clustered minority bits (whole `0xFF` bytes at ~10% density) cost far fewer bits under a
/// low-density table than under the table matching the bit density. The encoder must pick a table
/// no worse than the density-matched one.
#[test]
fn test_rans_table_choice_beats_density_table_on_clustered_bits() -> Result<()> {
    let len = 4096usize;
    let mut rng = StdRng::seed_from_u64(0x91A5_0002);
    let bm: Vec<u8> = (0..len / 8)
        .map(|_| {
            if rng.random_range(0..10u32) == 0 {
                0xFF
            } else {
                0
            }
        })
        .collect();
    let k_right: usize = bm.iter().map(|b| b.count_ones() as usize).sum();

    let mut words = Vec::new();
    let mut hdr = Vec::new();
    let mut body = Vec::new();
    write_node_bitmap(
        &bm, len, k_right, 0, true, true, &mut words, &mut hdr, &mut body, 0,
    );
    let BitmapMarker::Rans { table, .. } = BitmapMarker::from_byte(hdr[0])? else {
        unreachable!("expected a rANS bitmap");
    };
    let chosen = usize::from(table);

    let density_idx = ((k_right * 128 + len) / (2 * len))
        .saturating_sub(1)
        .min(15);
    let mut chosen_words = Vec::new();
    encode_static_byte_rans_into(&bm, len, false, chosen, &mut chosen_words);
    let mut density_words = Vec::new();
    encode_static_byte_rans_into(&bm, len, false, density_idx, &mut density_words);
    assert_ne!(chosen, density_idx);
    assert!(
        chosen_words.len() < density_words.len(),
        "chosen table {chosen} ({} words) should beat density table {density_idx} ({} words)",
        chosen_words.len(),
        density_words.len()
    );
    Ok(())
}

#[test]
fn test_rans_neon_recip32_exhaustive_exactness() {
    use crate::simd::rans_neon_pack_entry;

    let scalar_neon_div = |s: u32, packed: u64| -> u32 {
        let recip32 = packed as u32;
        let meta32 = (packed >> 32) as u32;
        let sh = (-((meta32 as i32) >> 24)) as u32;
        let hi32 = ((u64::from(s + 1) * u64::from(recip32)) >> 32) as u32;
        hi32 >> sh
    };

    for freq in 1u16..=2047 {
        let d = u32::from(freq);
        let x_max = d << 20;
        let recip64 = if d == 1 {
            1u64 << 43
        } else {
            ((1u64 << 43) / u64::from(d)) + 1
        };
        let packed = rans_neon_pack_entry(freq, 0);
        let recip32 = u128::from(packed as u32);
        let sh = (-(((packed >> 32) as i32) >> 24)) as u32;
        let k = 32 + sh;

        // 1. Exact algebraic certificate proving `(((s + 1) * recip32) >> (32 + sh)) == s / d`
        //    across ALL `s in 0..x_max` (`q in 0..(1 << 20)`, `rem in 0..d`):
        //    By linearity of `(s + 1) * recip32`, bucket `q` (`s = q * d + rem`) stays inside
        //    `[q << k, (q + 1) << k)` for every `q in 0..(1 << 20)` iff it holds at `rem = 0` and
        //    `rem = d - 1` at the extreme quotients `q = 0` and `q = (1 << 20) - 1`.
        for q in [0u128, (1u128 << 20) - 1] {
            let s_lo = q * u128::from(d);
            let s_hi = s_lo + u128::from(d - 1);
            assert_eq!(
                ((s_lo + 1) * recip32) >> k,
                q,
                "underflow at freq={freq}, q={q}"
            );
            assert_eq!(
                ((s_hi + 1) * recip32) >> k,
                q,
                "overflow at freq={freq}, q={q}"
            );
        }

        // 2. Direct comparison against `(u64::from(s) * recip64) >> 43` and `s / d` (and on
        //    `aarch64`, actual NEON `UMULL`/`UMULL2`/`UZP2`/`USHL` execution) across critical
        //    state ranges (`0..128`, `32768..32896`, `65536..65664`, `(x_max - 128)..x_max`, and
        //    quotient boundaries).
        let mut samples = Vec::with_capacity(600);
        for base in [0u32, 32_768, 65_536, x_max.saturating_sub(128)] {
            for off in 0..128u32 {
                let s = base.saturating_add(off);
                if s < x_max {
                    samples.push(s);
                }
            }
        }
        for q_step in [1u32, 17, 1_024, 32_768, (1 << 20) - 1] {
            let s_lo = q_step * d;
            if s_lo < x_max {
                samples.push(s_lo - 1);
                samples.push(s_lo);
                samples.push(s_lo + (d - 1));
            }
        }
        while !samples.len().is_multiple_of(4) {
            samples.push(x_max - 1);
        }

        for chunk in samples.as_chunks::<4>().0 {
            let mut exp = [0u32; 4];
            for (lane, &s) in chunk.iter().enumerate() {
                let q_true = s / d;
                let q_r64 = ((u64::from(s).wrapping_mul(recip64)) >> 43) as u32;
                let q_r32 = scalar_neon_div(s, packed);
                assert_eq!(q_r64, q_true, "recip64 mismatch freq={freq}, s={s}");
                assert_eq!(q_r32, q_true, "recip32 mismatch freq={freq}, s={s}");
                exp[lane] = q_true;
            }
            #[cfg(all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little"
            ))]
            {
                let got = crate::simd::rans_div4_neon_for_tests(*chunk, [packed; 4]);
                assert_eq!(
                    got, exp,
                    "NEON rans_div4 mismatch freq={freq}, chunk={chunk:?}"
                );
            }
            let _ = exp;
        }
    }
}

#[test]
fn test_rans_simd_helpers_match_scalar() {
    use crate::simd::count_pop01238_bytes;
    use crate::simd::count_pop01238_bytes_scalar;
    use crate::simd::reverse_copy_u16_le;

    let mut rng = StdRng::seed_from_u64(0x514D_CA5E);
    for len in [
        0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 4_096,
    ] {
        let mut buf = vec![0u8; len];
        for b in &mut buf {
            *b = match rng.random_range(0..4u8) {
                0 => 0x00,
                1 => 0xFF,
                _ => rng.random::<u8>(),
            };
        }
        for flip in [0x00u8, 0xFFu8] {
            assert_eq!(
                count_pop01238_bytes(&buf, flip),
                count_pop01238_bytes_scalar(&buf, flip),
                "count_pop01238_bytes mismatch len={len}, flip={flip:#04x}"
            );
        }
    }

    for n_words in 0..=40usize {
        let words: Vec<u16> = (0..n_words).map(|i| (0x1200 + i * 37) as u16).collect();
        let expected: Vec<u8> = words.iter().rev().flat_map(|w| w.to_le_bytes()).collect();
        // Test unaligned destination offsets `0..4`.
        for off in 0..4usize {
            let mut dst = vec![0xA5u8; off + n_words * 2 + 4];
            // SAFETY: `dst[off..off + n_words * 2]` is in bounds.
            unsafe { reverse_copy_u16_le(&words, dst.as_mut_ptr().add(off)) };
            assert_eq!(
                &dst[off..off + n_words * 2],
                expected.as_slice(),
                "reverse_copy_u16_le mismatch n_words={n_words}, off={off}"
            );
            assert!(dst[..off].iter().all(|&b| b == 0xA5));
            assert!(dst[off + n_words * 2..].iter().all(|&b| b == 0xA5));
        }
    }
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[test]
fn test_rans_lane_states_and_truncated_words() -> Result<()> {
    if !crate::simd::test_only::has_avx2() {
        return Ok(());
    }
    with_each_simd_level(|| {
        for shape in 0..4 {
            let mut table = [0u32; 2048];
            for (s, slot) in table.iter_mut().enumerate() {
                let (symbol, bias, freq) = match shape {
                    0 => (s / 8, s % 8, 8),
                    1 => ((s / 128) * 17, s % 128, 128),
                    2 if s < 2000 => (0, s, 2000),
                    2 => (s - 1999, 0, 1),
                    _ => (153, s, 2048),
                };
                *slot = (symbol | bias << 8 | freq << 19) as u32;
            }
            for low_states in [false, true] {
                for n in [
                    0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1023,
                    2048,
                ] {
                    let mut random = 0x9E37_79B9u32;
                    let initial = core::array::from_fn(|i| {
                        random ^= random << 13;
                        random ^= random >> 17;
                        random ^= random << 5;
                        if low_states {
                            (1 << 15) + i as u32
                        } else {
                            (1 << 15) + random % ((1 << 31) - (1 << 15))
                        }
                    });
                    let words: Vec<[u8; 2]> = (0..n + 64)
                        .map(|_| {
                            random ^= random << 13;
                            random ^= random >> 17;
                            random ^= random << 5;
                            (random as u16).to_le_bytes()
                        })
                        .collect();
                    for xor_mask in [0, 255] {
                        let mut reference_states = initial;
                        let mut reference = vec![0u8; n];
                        let mut required = 0usize;
                        for i in 0..n.div_ceil(32) * 32 {
                            let lane = &mut reference_states[i % 32];
                            let slot = table[(*lane & 2047) as usize];
                            if i < n {
                                reference[i] = slot as u8 ^ xor_mask;
                            }
                            let mut next = (slot >> 19) * (*lane >> 11) + (slot >> 8 & 2047);
                            if next < 1 << 15 {
                                next = next << 16 | u32::from(u16::from_le_bytes(words[required]));
                                required += 1;
                            }
                            *lane = next;
                        }
                        let mut limits = vec![
                            0,
                            1,
                            7,
                            8,
                            15,
                            16,
                            17,
                            31,
                            32,
                            33,
                            required.saturating_sub(1),
                            required,
                            required + 1,
                            words.len(),
                        ];
                        for limit in &mut limits {
                            *limit = (*limit).min(words.len());
                        }
                        limits.sort_unstable();
                        limits.dedup();
                        for limit in limits {
                            let mut states = initial;
                            let mut out = vec![MaybeUninit::new(0xA5); n + 34];
                            let result = crate::simd::decode_byte_rans(
                                &mut states,
                                &table,
                                &words[..limit],
                                xor_mask,
                                1 << 15,
                                &mut out[17..17 + n],
                            )
                            .unwrap();
                            assert_eq!(
                                result.is_ok(),
                                limit >= required,
                                "shape={shape} low={low_states} n={n} limit={limit} required={required}"
                            );
                            // SAFETY: the entire allocation was initialized above.
                            let initialized: Vec<u8> =
                                out.iter().map(|x| unsafe { x.assume_init() }).collect();
                            assert!(initialized[..17].iter().all(|&x| x == 0xA5));
                            assert!(initialized[17 + n..].iter().all(|&x| x == 0xA5));
                            if let Ok(read) = result {
                                assert_eq!(read, required);
                                assert_eq!(states, reference_states);
                                assert_eq!(&initialized[17..17 + n], &reference);
                            } else {
                                assert_eq!(states, initial);
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    })
}
