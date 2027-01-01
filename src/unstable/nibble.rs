// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Eight interleaved nibble tANS states. The header stores a 16-bit alphabet
//! mask and one byte per present symbol except the last (implicit remainder).
//! Each byte contributes its low nibble first, then its high nibble. Eight
//! adjacent nibbles use independent lanes. A final partial group uses only
//! its active lanes. The reverse bitstream ends with eight 7-bit states and
//! a stop bit. The header mask and the bitstream are little-endian.

use alloc::vec::Vec;
use core::mem::MaybeUninit;

use crate::Result;
use crate::error::pivco_ensure;

const SIZE: usize = 128;
// Odd stride visits every state exactly once modulo 128.
const STEP: usize = 83;
const LENGTHS: core::ops::RangeInclusive<usize> = 8..=32_768;
const TRAILER: usize = 8; // Eight 7-bit states, stop bit and byte padding.

fn max_payload(header: usize, n: usize) -> usize {
    // Each of 2*n symbols emits at most seven bits. The final partial byte
    // shares the last eight bytes with the states and stop bit.
    header + TRAILER + n * 14 / 8
}

fn model(src: &[u8]) -> ([u32; 16], [u32; 16], u16) {
    // A full flat stream can contribute 65,536 copies of a nibble.
    let mut hist = [[0u32; 16]; 2];
    for &b in src {
        hist[0][usize::from(b & 15)] += 1;
        hist[1][usize::from(b >> 4)] += 1;
    }
    let n = 2 * src.len() as u32;
    let mut counts = [0; 16];
    let mut freq = [0; 16];
    let mut mask = 0;
    let mut total = 0;
    let mut rem = [0i32; 16];
    for i in 0..16 {
        let count = hist[0][i] + hist[1][i];
        counts[i] = count;
        if count != 0 {
            mask |= 1 << i;
            let scaled = count * 128;
            freq[i] = ((scaled + n / 2) / n).max(1);
            total += freq[i];
            rem[i] = scaled as i32 - (freq[i] * n) as i32;
        }
    }
    // Distribute rounding errors without dropping any observed symbol.
    while total != 128 {
        let add = total < 128;
        let min_freq = if add { 1 } else { 2 };
        let mut best = i32::MIN;
        let mut index = 0;
        for i in 0..16 {
            let score = if add { rem[i] } else { -rem[i] };
            if freq[i] >= min_freq && score > best {
                best = score;
                index = i;
            }
        }
        if add {
            freq[index] += 1;
            rem[index] -= n as i32;
            total += 1;
        } else {
            freq[index] -= 1;
            rem[index] += n as i32;
            total -= 1;
        }
    }
    (freq, counts, mask)
}

/// Append one region including its model, rolling back if the budget runs out.
pub(super) fn encode(src: &[u8], limit: usize, out: &mut Vec<u8>) -> bool {
    if !LENGTHS.contains(&src.len()) || limit < 10 {
        return false;
    }
    let (freq, counts, mut mask) = model(src);
    let header = 1 + mask.count_ones() as usize;
    let limit = limit.min(max_payload(header, src.len()));
    if header + TRAILER > limit {
        return false;
    }
    // For frequency f, x >> bits must be in f..2*f. Even starting at
    // x = 128, reaching at most 2*f - 1 requires the shift below.
    // The trailer absorbs up to seven leftover bits, so round down.
    let mut min_bits = 0;
    for i in 0..16 {
        if freq[i] != 0 {
            min_bits += counts[i] * (7 - (2 * freq[i] - 1).ilog2());
        }
    }
    if header + TRAILER + min_bits as usize / 8 > limit {
        return false;
    }
    let start = out.len();
    out.extend_from_slice(&mask.to_le_bytes());
    let mut enc = [(0u32, 0u32); 16];
    let mut prefix = 0;
    while mask != 0 {
        let i = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let f = freq[i];
        if mask != 0 {
            out.push(f as u8);
        }
        // The delta selects one of two adjacent output widths. Spreading
        // the symbol prefix by STEP mirrors the decoder table directly.
        let b = 7 - (f - 1).max(1).ilog2();
        enc[i] = ((b << 16) - (f << b), prefix + 128 - f);
        prefix += f;
    }
    // Each group emits at most 56 bits, plus seven carried from the last.
    out.resize(start + limit, 0);
    let mut pos = start + header;
    let mut word = 0u64;
    let mut used = 0;
    let mut states = [128u32; 8];
    for group in src.chunks(4).rev() {
        for (j, &b) in group.iter().enumerate().rev() {
            for k in (0..2).rev() {
                let lane = 2 * j + k;
                let (delta, base) = enc[usize::from((b >> (4 * k)) & 15)];
                let x = states[lane];
                let bits = (x + delta) >> 16;
                word |= u64::from(x & ((1 << bits) - 1)) << used;
                used += bits;
                states[lane] = 128 + ((((x >> bits) + base) * STEP as u32) & 127);
            }
        }
        out[pos..pos + 8].copy_from_slice(&word.to_le_bytes());
        pos += used as usize / 8;
        if pos + TRAILER > start + limit {
            out.truncate(start);
            return false;
        }
        word >>= used & !7;
        used &= 7;
    }
    for x in states.into_iter().rev() {
        word |= u64::from(x & 127) << used;
        used += 7;
    }
    word |= 1 << used;
    out[pos..pos + 8].copy_from_slice(&word.to_le_bytes());
    out.truncate(pos + 8);
    true
}

fn table(mut mask: u16, counts: &[u8]) -> Result<[u32; SIZE]> {
    let mut dec = [0; SIZE];
    let mut pos = 0;
    let mut remaining = 128u32;
    let mut it = counts.iter();
    while mask != 0 {
        let sym = mask.trailing_zeros();
        mask &= mask - 1;
        let f = it.next().map_or(remaining, |&x| u32::from(x));
        pivco_ensure!(f != 0 && f <= remaining, "Invalid nibble frequency");
        remaining -= f;
        for x in f..2 * f {
            let bits = 7 - x.ilog2();
            let base = (x << bits) - 128;
            // Pack symbol, next-state base and width.
            dec[pos] = sym | (base << 8) | (bits << 24);
            pos = (pos + STEP) & 127;
        }
    }
    Ok(dec)
}

#[inline]
fn window(src: &[u8], left: usize) -> u64 {
    // At least 56 bits are available before the cursor, or the entire
    // remaining prefix when fewer than 56 bits remain.
    let start = (left / 8).saturating_sub(7);
    let raw = src[start..]
        .first_chunk::<8>()
        .unwrap_or_else(|| unreachable!());
    u64::from_le_bytes(*raw).rotate_left((8 * start) as u32)
}

/// Restore exactly `ceil(len / 8)` bytes. Unused high bits must be zero.
pub(super) fn decode(payload: &[u8], len: usize, scratch: &mut [MaybeUninit<u8>]) -> Result<()> {
    let n = len.div_ceil(8);
    pivco_ensure!(
        LENGTHS.contains(&n) && n <= scratch.len() && payload.len() >= 10,
        "Invalid nibble length"
    );
    let mask = u16::from_le_bytes([payload[0], payload[1]]);
    let header = 1 + mask.count_ones() as usize;
    pivco_ensure!(
        mask != 0 && payload.len() >= header + TRAILER && payload.len() <= max_payload(header, n),
        "Invalid nibble header"
    );
    let dec = table(mask, &payload[2..header])?;
    let src = &payload[header..];
    let last = src[src.len() - 1];
    pivco_ensure!(last != 0, "Missing nibble stop bit");
    let mut left = (src.len() - 1) * 8 + last.ilog2() as usize;
    let word = window(src, left);
    let mut states = [0usize; 8];
    for s in &mut states {
        left -= 7;
        *s = (word.rotate_right(left as u32) & 127) as usize;
    }
    let mut tail = 0;
    // The four-byte body lets the compiler unroll all eight state updates.
    let mut emit = |group: &mut [MaybeUninit<u8>]| -> Result<()> {
        let entries = states.map(|s| dec[s & 127]);
        let word = window(src, left);
        let mut cursor = left;
        for lane in 0..group.len() * 2 {
            let entry = entries[lane];
            let bits = entry >> 24;
            cursor = cursor.wrapping_sub(bits as usize);
            let value = word.rotate_right(cursor as u32) as u32 & ((1 << bits) - 1);
            states[lane] = (((entry >> 8) & 127) + value) as usize;
        }
        // Any subtraction past the first bit wraps and fails this check.
        pivco_ensure!(cursor <= left, "Truncated nibble data");
        left = cursor;
        for (j, d) in group.iter_mut().enumerate() {
            tail = (entries[2 * j] | (entries[2 * j + 1] << 4)) as u8;
            d.write(tail);
        }
        Ok(())
    };
    let (groups, partial) = scratch[..n].as_chunks_mut::<4>();
    for group in groups {
        emit(group)?;
    }
    if !partial.is_empty() {
        emit(partial)?;
    }
    pivco_ensure!(
        left == 0 && states == [0; 8],
        "Invalid nibble terminal states"
    );
    pivco_ensure!(
        len.is_multiple_of(8) || tail >> (len % 8) == 0,
        "Nonzero nibble bitmap tail"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    fn round_trip(src: &[u8], bits: usize) -> Result<()> {
        let mut encoded = vec![0x12, 0x34];
        assert!(encode(src, usize::MAX, &mut encoded));
        assert_eq!(&encoded[..2], &[0x12, 0x34]);
        let wire = &encoded[2..];
        assert_eq!(bits.div_ceil(8), src.len());
        let mut scratch = vec![MaybeUninit::uninit(); src.len()];
        decode(wire, bits, &mut scratch)?;
        for (actual, &expected) in scratch.iter().zip(src) {
            // SAFETY: success initialized exactly the requested output bytes.
            assert_eq!(unsafe { actual.assume_init() }, expected);
        }
        let mut buf = vec![0xab];
        assert!(!encode(src, wire.len() - 1, &mut buf));
        assert_eq!(&buf, &[0xab]);
        assert!(encode(src, wire.len(), &mut buf));
        assert_eq!(&buf[1..], wire);
        Ok(())
    }

    #[test]
    fn nibble_round_trip_miri() -> Result<()> {
        // Exercise all four group lengths and every number of unused tail bits.
        for n in 8..=15 {
            let mut src: Vec<_> = (0..n).map(|i| (i * 37 + 11) as u8).collect();
            let pad = n % 8;
            src[n - 1] &= u8::MAX >> pad;
            round_trip(&src, n * 8 - pad)?;
        }
        // A one-symbol model still goes through the ordinary state machine.
        round_trip(&[0xff; 9], 72)
    }

    #[test]
    fn nibble_models_and_block_boundaries() -> Result<()> {
        let mut seed = 97u32;
        for n in (8..=64).chain([127, 128, 129, 511, 4096, 32_767, 32_768]) {
            for pattern in 0..5 {
                let mut src = vec![0; n];
                for b in &mut src {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    *b = match pattern {
                        0 => 0,
                        1 => 255,
                        2 => u8::from(seed.is_multiple_of(257)),
                        3 => (seed as u8) & 0x11,
                        _ => seed as u8,
                    };
                }
                round_trip(&src, n * 8)?;
            }
        }
        Ok(())
    }

    #[test]
    fn uniform_model_checks_the_exact_budget_before_allocating() {
        // Each nibble has frequency eight, so every transition emits four bits.
        let src = [0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe].repeat(64);
        let exact = 17 + src.len() + TRAILER;
        let mut out = Vec::new();
        assert!(!encode(&src, exact - 1, &mut out));
        assert_eq!(out.capacity(), 0);
        assert!(encode(&src, exact, &mut out));
        assert_eq!(out.len(), exact);
    }

    #[test]
    fn nibble_rejects_invalid_sizes_and_models() {
        let mut buf = vec![0xcc];
        assert!(!encode(&[0; 7], usize::MAX, &mut buf));
        assert!(!encode(&vec![0; 32_769], usize::MAX, &mut buf));
        assert!(!encode(&[0; 8], 0, &mut buf));
        assert_eq!(&buf, &[0xcc]);

        let mut data = vec![];
        assert!(encode(&[0x9a; 256], 256, &mut data));
        let mut scratch = [MaybeUninit::uninit(); 256];
        let bits = 256 * 8;
        for bad in [0, 56, bits - 8, bits - 1, bits + 1, usize::MAX] {
            assert!(decode(&data, bad, &mut scratch).is_err());
        }
        assert!(decode(&data, bits, &mut scratch[..255]).is_err());
        for end in 0..data.len() {
            assert!(decode(&data[..end], bits, &mut scratch).is_err());
        }
        for count in [0, 128, 129, 255] {
            data[2] = count;
            assert!(decode(&data, bits, &mut scratch).is_err());
        }
        data[..2].fill(0);
        assert!(decode(&data, bits, &mut scratch).is_err());
    }

    #[test]
    fn nibble_partial_group_corruption_miri() {
        // Unequal frequencies exercise variable widths and a six-lane tail.
        let src = [0, 1, 0x12, 0, 3, 0, 0x10, 0, 0, 0x21, 0x13, 1, 0, 0, 0x30];
        let mut wire = Vec::new();
        assert!(encode(&src, usize::MAX, &mut wire));
        let mut scratch = [MaybeUninit::uninit(); 15];
        let bits = src.len() * 8;
        for i in 0..wire.len() {
            assert!(decode(&wire[..i], bits, &mut scratch).is_err());
            for shift in 0..8 {
                // A changed bit can still describe a valid stream.
                wire[i] ^= 1 << shift;
                let _ = decode(&wire, bits, &mut scratch);
                wire[i] ^= 1 << shift;
            }
        }
    }

    #[test]
    fn nibble_rejects_unused_bits_and_nonterminal_states() {
        let mut data = vec![];
        assert!(encode(&[0x11; 32], 10, &mut data));
        // No symbol emits any bits, so the entire stream is the mask,
        // eight zero states and the stop bit at bit 56.
        assert_eq!(&data, &[2, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        let mut scratch = [MaybeUninit::uninit(); 32];
        for bit in 16..80 {
            let mut corrupt = data.clone();
            corrupt[bit / 8] ^= 1 << (bit % 8);
            assert!(decode(&corrupt, 256, &mut scratch).is_err());
        }
        data.push(1);
        assert!(decode(&data, 256, &mut scratch).is_err());
    }
}
