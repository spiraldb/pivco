// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Predict packed partition bits from a fixed distance back, then omit zero
//! residual bytes. Each group of eight bytes has a literal mask. An optional
//! leading bitset lets us omit entire empty groups.

use alloc::vec::Vec;
use core::mem::MaybeUninit;

use crate::Result;
use crate::error::{pivco_bail, pivco_ensure};

const MAX_BYTES: usize = 32_768;
const LAGS: [u32; 8] = [0, 1, 2, 4, 8, 16, 32, 64];

fn residual(x: u64, prev: u64, lag: u32) -> u64 {
    match lag {
        0 => x,
        64 => x ^ prev,
        _ => x ^ (x << lag) ^ (prev >> (64 - lag)),
    }
}

fn words(src: &[u8]) -> impl Iterator<Item = (u64, u64, u64)> + '_ {
    let mut prev = 0;
    src.chunks(8).map(move |s| {
        let mut bytes = [0; 8];
        bytes[..s.len()].copy_from_slice(s);
        let x = u64::from_le_bytes(bytes);
        let valid = u64::MAX >> (8 * (8 - s.len()));
        let word = (x, prev, valid);
        prev = x;
        word
    })
}

// Set the high bit of each nonzero byte without carry between bytes,
// then gather those eight bits in their original order.
fn mask(x: u64) -> u8 {
    const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    let flags = (((x & LOW) + LOW) | x) & !LOW;
    (flags.wrapping_mul(0x0002_0408_1020_4081) >> 56) as u8
}

pub(super) fn encode(src: &[u8], limit: usize, out: &mut Vec<u8>) -> bool {
    src.len() >= 16 && encode_residuals(src, limit, out)
}

fn encode_residuals(src: &[u8], limit: usize, out: &mut Vec<u8>) -> bool {
    if src.is_empty() || src.len() > MAX_BYTES {
        return false;
    }
    let groups = src.len().div_ceil(8);
    let flags = groups.div_ceil(8);
    if 1 + flags > limit {
        return false;
    }
    let mut counts = [(0usize, 0usize); LAGS.len()];
    for (x, prev, valid) in words(src) {
        for (lag, (literals, active)) in LAGS.into_iter().zip(&mut counts) {
            let y = residual(x, prev, lag) & valid;
            *literals += mask(y).count_ones() as usize;
            *active += usize::from(y != 0);
        }
    }
    let mut best = (usize::MAX, 0, false);
    for (lag, (literals, active)) in LAGS.into_iter().zip(counts) {
        let sparse = flags + active;
        best = best.min((1 + literals + groups.min(sparse), lag, sparse < groups));
    }
    let (size, lag, sparse) = best;
    if size > limit {
        return false;
    }
    let start = out.len();
    out.push(lag as u8 | (u8::from(sparse) << 7));
    if sparse {
        out.resize(start + 1 + flags, 0);
    }
    for (i, (x, prev, valid)) in words(src).enumerate() {
        let y = residual(x, prev, lag) & valid;
        if sparse {
            if y == 0 {
                continue;
            }
            out[start + 1 + i / 8] |= 1 << (i % 8);
        }
        let mut m = mask(y);
        out.push(m);
        while m != 0 {
            out.push((y >> (8 * m.trailing_zeros())) as u8);
            m &= m - 1;
        }
    }
    debug_assert_eq!(out.len() - start, size);
    true
}

use crate::simd::expand_xor as expand;

#[inline]
fn unpack<const LAG: u32>(flags: &[u8], mut src: &[u8], out: &mut [MaybeUninit<u8>]) -> Result<()> {
    // Repeat the last LAG bits of each word across its successor. This lets
    // the prefix XOR within each word run independently of the carry chain.
    let repeat = if LAG == 0 || LAG == 64 {
        1
    } else {
        u64::MAX / ((1u64 << LAG) - 1)
    };
    let mut carry = 0u64;
    let mut next = |active: bool, width: usize, carry: &mut u64| -> Result<u64> {
        let mut x = 0;
        if active {
            pivco_ensure!(!src.is_empty(), "Missing XOR mask");
            let m = src[0];
            src = &src[1..];
            let n = m.count_ones() as usize;
            pivco_ensure!(
                usize::from(m) < 1 << width && n <= src.len(),
                "Invalid XOR literals"
            );
            x = expand(m, src);
            src = &src[n..];
        }
        if LAG != 0 {
            let mut shift = LAG;
            while shift < 64 {
                x ^= x << shift;
                shift *= 2;
            }
            x ^= *carry;
            *carry = (x >> (64 - LAG)).wrapping_mul(repeat);
        }
        Ok(x)
    };
    let (full, tail) = out.as_chunks_mut::<8>();
    if flags.is_empty() {
        for dst in full.iter_mut() {
            *dst = next(true, 8, &mut carry)?
                .to_le_bytes()
                .map(MaybeUninit::new);
        }
    } else {
        for (j, group) in full.chunks_mut(8).enumerate() {
            // Zero residuals repeat the same carry for all eight words.
            let active = flags[j];
            if active == 0 {
                group.fill(carry.to_le_bytes().map(MaybeUninit::new));
                continue;
            }
            for (k, dst) in group.iter_mut().enumerate() {
                *dst = next(active & (1 << k) != 0, 8, &mut carry)?
                    .to_le_bytes()
                    .map(MaybeUninit::new);
            }
        }
    }
    if !tail.is_empty() {
        let i = full.len();
        let active = flags.is_empty() || flags[i / 8] & (1 << (i % 8)) != 0;
        let word = next(active, tail.len(), &mut carry)?;
        for (d, b) in tail.iter_mut().zip(word.to_le_bytes()) {
            d.write(b);
        }
    }
    pivco_ensure!(src.is_empty(), "Trailing XOR literals");
    Ok(())
}

pub(super) fn decode(payload: &[u8], len: usize, scratch: &mut [MaybeUninit<u8>]) -> Result<()> {
    let n = len.div_ceil(8);
    pivco_ensure!(
        len != 0 && n <= MAX_BYTES && n <= scratch.len() && payload.len() >= 2,
        "Invalid XOR length"
    );
    let out = &mut scratch[..n];
    let groups = n.div_ceil(8);
    let size = if payload[0] & 0x80 == 0 {
        0
    } else {
        groups.div_ceil(8)
    };
    pivco_ensure!(size < payload.len(), "Truncated XOR group flags");
    let (flags, src) = payload[1..].split_at(size);
    if size != 0 && !groups.is_multiple_of(8) {
        pivco_ensure!(
            flags[size - 1] >> (groups % 8) == 0,
            "Invalid XOR group flags"
        );
    }
    match payload[0] & 0x7f {
        0 => unpack::<0>(flags, src, out),
        1 => unpack::<1>(flags, src, out),
        2 => unpack::<2>(flags, src, out),
        4 => unpack::<4>(flags, src, out),
        8 => unpack::<8>(flags, src, out),
        16 => unpack::<16>(flags, src, out),
        32 => unpack::<32>(flags, src, out),
        64 => unpack::<64>(flags, src, out),
        _ => pivco_bail!("Invalid XOR lag"),
    }?;
    if !len.is_multiple_of(8) {
        // SAFETY: unpack initialized every output byte before returning success.
        let last = unsafe { out[n - 1].assume_init() };
        pivco_ensure!(last >> (len % 8) == 0, "Nonzero XOR bitmap tail");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn xor_lags_and_tails_miri() -> Result<()> {
        for lag in LAGS.map(|n| n as usize) {
            for len in crate::tests::sizes(455usize..=520, &[455, 512, 513]) {
                let n = len.div_ceil(8);
                let mut bitmap = vec![0u8; n];
                // Construct the answer bit by bit, crossing group boundaries.
                let mut residuals = vec![0u8; n];
                for i in 0..len {
                    let delta = u8::from((i % 113) < 7 || i == len - 1);
                    let mut bit = delta;
                    if lag != 0 && i >= lag {
                        bit ^= (bitmap[(i - lag) / 8] >> ((i - lag) % 8)) & 1;
                    }
                    bitmap[i / 8] |= bit << (i % 8);
                    residuals[i / 8] |= delta << (i % 8);
                }
                // Prediction also covers the unused zero bits in the last byte.
                for i in len..n * 8 {
                    if lag != 0 {
                        let prev = (bitmap[(i - lag) / 8] >> ((i - lag) % 8)) & 1;
                        residuals[i / 8] |= prev << (i % 8);
                    }
                }
                let mut out = vec![MaybeUninit::uninit(); n];
                for sparse in [false, true] {
                    let mut payload = vec![lag as u8 | (u8::from(sparse) << 7)];
                    if sparse {
                        payload.resize(1 + n.div_ceil(64), 0);
                    }
                    for (i, chunk) in residuals.chunks(8).enumerate() {
                        if sparse {
                            if chunk.iter().all(|&b| b == 0) {
                                continue;
                            }
                            payload[1 + i / 8] |= 1 << (i % 8);
                        }
                        let index = payload.len();
                        payload.push(0);
                        for (j, &byte) in chunk.iter().enumerate() {
                            if byte != 0 {
                                payload[index] |= 1 << j;
                                payload.push(byte);
                            }
                        }
                    }
                    decode(&payload, len, &mut out)?;
                    // SAFETY: successful decode initialized every output byte.
                    assert_eq!(
                        out.iter()
                            .map(|b| unsafe { b.assume_init() })
                            .collect::<Vec<_>>(),
                        bitmap
                    );
                }
                let mut encoded = vec![42];
                assert!(encode_residuals(&bitmap, usize::MAX, &mut encoded));
                let mut copy = vec![42];
                assert!(!encode_residuals(&bitmap, encoded.len() - 2, &mut copy));
                assert_eq!(copy, [42]);
                assert!(encode_residuals(&bitmap, encoded.len() - 1, &mut copy));
                assert_eq!(copy, encoded);
                decode(&encoded[1..], len, &mut out)?;
                // SAFETY: successful decode initialized every output byte.
                assert_eq!(
                    out.iter()
                        .map(|b| unsafe { b.assume_init() })
                        .collect::<Vec<_>>(),
                    bitmap
                );
            }
        }
        Ok(())
    }

    #[test]
    fn xor_masks_and_rejections_miri() -> Result<()> {
        for m in crate::tests::sizes(0u8..=255, &[0, 1, 0x55, 0xfe, 0xff]) {
            let bytes = core::array::from_fn(|j| if m & (1 << j) == 0 { 0 } else { (j + 1) as u8 });
            let x = u64::from_le_bytes(bytes);
            assert_eq!(mask(x), m);
            let literals: Vec<_> = bytes.into_iter().filter(|&b| b != 0).collect();
            assert_eq!(expand(m, &literals), x);
            let mut padded = literals;
            padded.resize(8, 0xab);
            assert_eq!(expand(m, &padded), x);
        }
        // Two zero flag bytes between the first group and a partial tail.
        let mut repeated = [MaybeUninit::uninit(); 193];
        decode(&[0x84, 1, 0, 0, 0, 1, 3], 193 * 8, &mut repeated)?;
        // SAFETY: successful decode initialized every output byte.
        assert_eq!(repeated.map(|b| unsafe { b.assume_init() }), [0x33; 193]);

        let mut payload = Vec::new();
        assert!(!encode(&[], 10, &mut payload));
        assert!(encode(&[0x33; 32], 32, &mut payload));
        assert_eq!(payload, [0x84, 1, 1, 3]);
        let mut out = [MaybeUninit::uninit(); 32];
        decode(&payload, 256, &mut out)?;
        for end in 0..payload.len() {
            assert!(decode(&payload[..end], 256, &mut out).is_err());
        }
        for (bad, len) in [
            (&[3, 0][..], 8),
            (&[0, 0], 0),
            (&[0x80, 0], 257),
            (&[0x80, 0], usize::MAX),
            (&[0x80, 2], 8),
            (&[0, 2, 1], 8),
            (&[0, 1, 128], 7),
            (&[0, 0, 1], 8),
            (&[0, 255, 1], 64),
        ] {
            assert!(decode(bad, len, &mut out).is_err());
        }
        Ok(())
    }
}
