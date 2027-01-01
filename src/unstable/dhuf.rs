// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Dynamic canonical Huffman coding for packed bitmap and flat-subtree bytes.
//!
//! The first byte selects a codebook. Tags 1 through 11 give the maximum
//! code length, 12 selects a presence bitmap with packed lengths, and 13
//! selects all 256 packed lengths. Zero is reserved. The alphabet must have
//! at least two symbols and the codes must form a complete prefix tree.
//!
//! Regions with fewer than 256 bytes use one MSB-first bitstream. Larger
//! regions have four streams for byte positions modulo four. Three
//! little-endian u16 byte lengths precede the streams, with the final
//! length determined by the enclosing payload. Each stream ends on a byte
//! boundary with zero padding. The decoded bytes retain their LSB-first
//! bitmap or flat-code layout.

use crate::Result;
use crate::error::{pivco_bail, pivco_ensure};
use alloc::vec::Vec;
use core::mem::MaybeUninit;

const MAX: usize = 11;
const MASK: u8 = 12;
const DENSE: u8 = 13;
// The writer's trial threshold is independent of the decoder's wire limits.
const MIN_TRIAL_BYTES: usize = 2_048;
const FOUR_STREAMS: usize = 256;
const REGION_BYTES: core::ops::RangeInclusive<usize> = 16..=32_768;

// The shortest available header wins. For small alphabets store counts at
// each depth except the last (implied by completeness), then the symbols
// in code order. Otherwise use packed lengths, optionally omitting zeros.
fn header(lens: &[u8; 256], counts: &[usize; MAX + 1], max: usize, out: &mut Vec<u8>) {
    let n = 256 - counts[0];
    let masked = 33 + n.div_ceil(2);
    if n + max <= masked.min(129) {
        out.push(max as u8);
        for &c in &counts[1..max] {
            out.push(c as u8);
        }
        for d in 1..=max {
            for (s, &l) in lens.iter().enumerate() {
                if usize::from(l) == d {
                    out.push(s as u8);
                }
            }
        }
    } else if masked < 129 {
        out.push(MASK);
        let start = out.len();
        out.resize(start + masked - 1, 0);
        let mut i = 0;
        for (s, &l) in lens.iter().enumerate() {
            if l != 0 {
                out[start + s / 8] |= 1 << (s % 8);
                out[start + 32 + i / 2] |= l << (4 * (i % 2));
                i += 1;
            }
        }
    } else {
        out.push(DENSE);
        for &[a, b] in lens.as_chunks::<2>().0 {
            out.push(a | (b << 4));
        }
    }
}

pub(super) fn encode(src: &[u8], limit: usize, out: &mut Vec<u8>) -> bool {
    src.len() >= MIN_TRIAL_BYTES && encode_bytes(src, limit.min(src.len() - src.len() / 4 - 3), out)
}

fn encode_bytes(src: &[u8], limit: usize, out: &mut Vec<u8>) -> bool {
    if !REGION_BYTES.contains(&src.len()) {
        return false;
    }
    let lanes = if src.len() >= FOUR_STREAMS { 4 } else { 1 };
    let directory = 2 * (lanes - 1);
    // At least two symbols, a tag, and one bit per symbol.
    if 3 + directory + src.len().div_ceil(8) > limit {
        return false;
    }
    let level = crate::simd::level();
    let mut hist = [0u64; 256];
    crate::tree::accumulate_histogram_at(level, src, &mut hist);
    if hist[usize::from(src[0])] == src.len() as u64 {
        return false;
    }
    let lens =
        crate::tree::huffman_code_lens(level, &hist, MAX as u8, crate::JointEffort::Plain, false);
    let mut counts = [0usize; MAX + 1];
    let mut bits = 0usize;
    let mut max = 0;
    for (&l, &freq) in lens.iter().zip(&hist) {
        let d = usize::from(l);
        counts[d] += 1;
        bits += d * freq as usize;
        max = max.max(d);
    }
    let start = out.len();
    if bits.div_ceil(8) + 3 + directory > limit {
        return false;
    }
    header(&lens, &counts, max, out);
    let lengths = out.len();
    out.resize(lengths + directory, 0);
    if out.len() - start + bits.div_ceil(8) > limit {
        out.truncate(start);
        return false;
    }
    let mut next = [0u32; MAX + 1];
    for d in 2..=max {
        next[d] = (next[d - 1] + counts[d - 1] as u32) * 2;
    }
    let mut codes = [(0u32, 0u8); 256];
    for (s, &l) in lens.iter().enumerate() {
        if l == 0 {
            continue;
        }
        let code = &mut next[usize::from(l)];
        codes[s] = (*code, l);
        *code += 1;
    }
    out.reserve(bits.div_ceil(8) + lanes);
    for lane in 0..lanes {
        let stream = out.len();
        let (mut value, mut held) = (0u32, 0u8);
        for &sym in src[lane..].iter().step_by(lanes) {
            let (code, width) = codes[usize::from(sym)];
            value = (value << width) | code;
            held += width;
            while held >= 8 {
                held -= 8;
                out.push((value >> held) as u8);
            }
        }
        if held != 0 {
            out.push((value << (8 - held)) as u8);
        }
        if lane + 1 < lanes {
            let size = (out.len() - stream) as u16;
            let offset = lengths + 2 * lane;
            out[offset..offset + 2].copy_from_slice(&size.to_le_bytes());
        }
    }
    if out.len() - start > limit {
        out.truncate(start);
        return false;
    }
    true
}

fn table(src: &[u8], lut: &mut [u16; 1 << MAX]) -> Result<(usize, usize)> {
    let tag = src[0];
    let mut lengths = [0u8; 256];
    let mut pos = 1;
    match tag {
        1..=11 => {
            let max = usize::from(tag);
            pivco_ensure!(src.len() >= max, "Truncated Huffman counts");
            pos = max;
            // Each unassigned prefix contributes two available slots
            // at the next depth. The last depth must fill every slot.
            let mut free = 1;
            let mut cursor = 0;
            for d in 1..=max {
                free *= 2;
                let n = if d == max { free } else { usize::from(src[d]) };
                pivco_ensure!(
                    n <= free && pos + n <= src.len() && free > 0,
                    "Invalid Huffman counts"
                );
                let mut previous = None;
                for &sym in &src[pos..pos + n] {
                    let len = &mut lengths[usize::from(sym)];
                    pivco_ensure!(*len == 0, "Duplicate Huffman symbol");
                    pivco_ensure!(previous.is_none_or(|p| sym > p), "Unsorted Huffman symbols");
                    previous = Some(sym);
                    *len = d as u8;
                    let end = cursor + (1 << (max - d));
                    lut[cursor..end].fill(((d as u16) << 8) | u16::from(sym));
                    cursor = end;
                }
                pos += n;
                free -= n;
            }
            return Ok((max, pos));
        }
        MASK => {
            pivco_ensure!(src.len() >= 33, "Truncated Huffman alphabet");
            let mut i = 0;
            for (s, l) in lengths.iter_mut().enumerate() {
                if src[1 + s / 8] & (1 << (s % 8)) != 0 {
                    pivco_ensure!(33 + i / 2 < src.len(), "Truncated Huffman lengths");
                    *l = (src[33 + i / 2] >> (4 * (i % 2))) & 15;
                    pivco_ensure!(*l != 0, "Zero Huffman length");
                    i += 1;
                }
            }
            pos += 32 + i.div_ceil(2);
            pivco_ensure!(i % 2 == 0 || src[pos - 1] < 16, "Nonzero length padding");
        }
        DENSE => {
            pivco_ensure!(src.len() >= 129, "Truncated Huffman lengths");
            for (pair, &v) in lengths.as_chunks_mut::<2>().0.iter_mut().zip(&src[1..129]) {
                *pair = [v & 15, v >> 4];
            }
            pos += 128;
        }
        _ => pivco_bail!("Invalid Huffman header"),
    }
    let mut counts = [0usize; MAX + 1];
    let mut max = 0;
    for &l in &lengths {
        let d = usize::from(l);
        pivco_ensure!(d <= MAX, "Invalid Huffman depth");
        max = max.max(d);
        counts[d] += 1;
    }
    let mut next = [0; MAX + 1];
    let mut total = 0;
    for d in 1..=max {
        next[d] = total;
        total += counts[d] << (max - d);
    }
    pivco_ensure!(max > 0 && total == 1 << max, "Invalid Huffman tree");
    for (s, &l) in lengths.iter().enumerate() {
        if l != 0 {
            let d = usize::from(l);
            let end = next[d] + (1 << (max - d));
            lut[next[d]..end].fill((u16::from(l) << 8) | s as u16);
            next[d] = end;
        }
    }
    Ok((max, pos))
}

#[inline]
fn window(stream: &[u8], bit: usize) -> u64 {
    let at = bit >> 3;
    // Zero extension makes the final lookahead safe. The caller checks
    // each exact consumed bit count after decoding all symbols.
    let value = if let Some(bytes) = stream.get(at..at + 8) {
        let mut word = [0; 8];
        word.copy_from_slice(bytes);
        u64::from_be_bytes(word)
    } else {
        let mut word = [0; 8];
        let tail = stream.get(at..).unwrap_or_default();
        word[..tail.len()].copy_from_slice(tail);
        u64::from_be_bytes(word)
    };
    value << (bit & 7)
}

// Four independent MSB-first bit reservoirs hide the lookup dependency.
// Five 11-bit symbols plus a 7-bit starting offset fit in each 64-bit load.
fn unpack<const N: usize>(
    src: &[u8],
    out: &mut [MaybeUninit<u8>],
    lut: &[u16; 1 << MAX],
    max: usize,
) -> Result<u8> {
    let mut streams = [&[][..]; N];
    let mut offset = 2 * (N - 1);
    pivco_ensure!(offset <= src.len(), "Truncated Huffman streams");
    for (j, stream) in streams.iter_mut().enumerate() {
        let end = if j + 1 == N {
            src.len()
        } else {
            offset + usize::from(u16::from_le_bytes([src[2 * j], src[2 * j + 1]]))
        };
        pivco_ensure!(
            end > offset && end <= src.len(),
            "Invalid Huffman stream offset"
        );
        *stream = &src[offset..end];
        offset = end;
    }
    let shift = 64 - max;
    let mut pos = [0usize; N];
    let mut last = 0;
    for block in out.chunks_mut(N * 5) {
        let mut cache = [0u64; N];
        for j in 0..N {
            cache[j] = window(streams[j], pos[j]);
        }
        let (groups, tail) = block.as_chunks_mut::<N>();
        for group in groups {
            for j in 0..N {
                let entry = lut[(cache[j] >> shift) as usize & ((1 << MAX) - 1)];
                last = entry as u8;
                group[j].write(last);
                cache[j] <<= entry >> 8;
                pos[j] += usize::from(entry >> 8);
            }
        }
        for (j, slot) in tail.iter_mut().enumerate() {
            let entry = lut[(cache[j] >> shift) as usize & ((1 << MAX) - 1)];
            last = entry as u8;
            slot.write(last);
            pos[j] += usize::from(entry >> 8);
        }
    }
    for j in 0..N {
        let used = pos[j];
        let bytes = streams[j];
        pivco_ensure!(used.div_ceil(8) == bytes.len(), "Invalid Huffman bit count");
        let pad = bytes.len() * 8 - used;
        pivco_ensure!(
            bytes[bytes.len() - 1] & ((1 << pad) - 1) == 0,
            "Nonzero Huffman stream padding"
        );
    }
    Ok(last)
}

pub(super) fn decode(payload: &[u8], len: usize, scratch: &mut [MaybeUninit<u8>]) -> Result<()> {
    let n = len.div_ceil(8);
    pivco_ensure!(
        REGION_BYTES.contains(&n) && n <= scratch.len() && payload.len() >= 2,
        "Invalid Huffman length"
    );
    let out = &mut scratch[..n];
    let mut lut = [0; 1 << MAX];
    let (max, pos) = table(payload, &mut lut)?;
    let last = if n >= FOUR_STREAMS {
        unpack::<4>(&payload[pos..], out, &lut, max)?
    } else {
        unpack::<1>(&payload[pos..], out, &lut, max)?
    };
    if !len.is_multiple_of(8) {
        pivco_ensure!(last >> (len % 8) == 0, "Nonzero Huffman bitmap tail");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn alphabets_stream_boundaries_and_limits_miri() -> Result<()> {
        let mut rng = 1_234_567_u32;
        let mut seen = [false; 14];
        let sizes = [
            16usize, 17, 127, 254, 255, 256, 257, 258, 259, 2048, 4095, 4096, 16_384, 32_768,
        ];
        let sizes: &[usize] = if cfg!(miri) { &[17, 257] } else { &sizes };
        for &n in sizes {
            for alphabet in [2, 3, 15, 40, 71, 191, 256] {
                let mut src: Vec<u8> = (0..n)
                    .map(|_| {
                        rng ^= rng << 13;
                        rng ^= rng >> 17;
                        rng ^= rng << 5;
                        (rng % alphabet) as u8
                    })
                    .collect();
                src[0] = 0;
                src[1] = 1;
                let pad = n % 8;
                src[n - 1] >>= pad;
                let mut wire = vec![0x55];
                assert!(encode_bytes(&src, usize::MAX, &mut wire));
                let data = &wire[1..];
                seen[usize::from(data[0])] = true;
                let mut dst = vec![MaybeUninit::uninit(); n + 1];
                let bits = 8 * n - pad;
                decode(data, bits, &mut dst)?;
                for (&byte, &slot) in src.iter().zip(&dst) {
                    // SAFETY: a successful decode initialized the first n bytes.
                    assert_eq!(unsafe { slot.assume_init() }, byte);
                }
                assert!(decode(&data[..data.len() - 1], bits, &mut dst).is_err());
                assert!(decode(data, bits, &mut dst[..n - 1]).is_err());
                let mut exact = vec![0x55];
                assert!(!encode_bytes(&src, data.len() - 1, &mut exact));
                assert_eq!(exact, [0x55]);
                assert!(encode_bytes(&src, data.len(), &mut exact));
                assert_eq!(wire, exact);
                exact.push(0);
                assert!(decode(&exact[1..], bits, &mut dst).is_err());
            }
        }
        assert!(seen[1] && seen[12]);
        if !cfg!(miri) {
            assert!(seen[13]);
        }
        Ok(())
    }

    #[test]
    fn malformed_codebooks_and_padding() {
        let mut dst = [MaybeUninit::uninit(); 256];
        for payload in [
            &[][..],
            &[0],
            &[0, 128],
            &[1, 2, 2, 0, 0],
            &[1, 2, 1, 0, 0],
            &[3, 1, 2, 0, 1, 2, 3],
            &[2, 1, 1, 1, 2, 0, 0],
            &[2, 3, 1, 2, 3, 4, 0],
            &[12, 0],
            &[13, 0],
            &[14, 0],
            &[1, 1, 2, 0, 0, 1],
            &[1, 1, 128, 0, 1],
        ] {
            assert!(decode(payload, 127, &mut dst).is_err());
        }
        let mut data = Vec::new();
        assert!(encode_bytes(&[1, 2].repeat(128), 128, &mut data));
        data[3..5].copy_from_slice(&u16::MAX.to_le_bytes());
        assert!(decode(&data, 2048, &mut dst).is_err());
        let mut wire = Vec::new();
        assert!(encode_bytes(&[1, 2, 0].repeat(7), 128, &mut wire));
        *wire.last_mut().expect("stream") |= 1;
        assert!(decode(&wire, 168, &mut dst).is_err());
    }

    #[test]
    fn trial_threshold_does_not_restrict_decoding() -> Result<()> {
        let src = [0, 1].repeat(MIN_TRIAL_BYTES / 2);
        let mut out = vec![0x31];
        assert!(!encode(&src[1..], usize::MAX, &mut out));
        assert_eq!(out, [0x31]);
        assert!(encode(&src, usize::MAX, &mut out));

        // Six bits per byte meet the 25% target before header costs only.
        let uniform: Vec<u8> = (0..MIN_TRIAL_BYTES).map(|i| (i % 64) as u8).collect();
        let mut trial = vec![0x31];
        assert!(!encode(&uniform, usize::MAX, &mut trial));
        assert_eq!(trial, [0x31]);

        // One-bit codes for symbols 2 and 9. A small region has no stream directory.
        let wire = [1, 2, 9, 0b1010_0001, 0b0100_0010];
        let mut dst = [MaybeUninit::uninit(); 16];
        let decoded = crate::unstable::Codec::Huffman.decode(&wire, 128, &mut dst)?;
        assert_eq!(decoded, [9, 2, 9, 2, 2, 2, 2, 9, 2, 9, 2, 2, 2, 2, 9, 2]);
        Ok(())
    }

    #[test]
    fn constant_and_out_of_range_regions_are_declined() {
        let mut out = vec![0x31];
        for n in [0, 1, 15, 16, 256, 32_768, 32_769] {
            assert!(!encode_bytes(&vec![0x42; n], usize::MAX, &mut out));
            assert_eq!(out, [0x31]);
        }
        for n in [15, 32_769] {
            let mut src = vec![1; n];
            src[0] = 0;
            assert!(!encode_bytes(&src, usize::MAX, &mut out));
            assert_eq!(out, [0x31]);
            let mut dst = vec![MaybeUninit::uninit(); n];
            assert!(decode(&[1, 1, 2, 0, 0], n * 8, &mut dst).is_err());
        }
    }

    #[test]
    fn packed_length_validation() {
        let mut lut = [0u16; 1 << MAX];
        // Only three symbols are present. They have code lengths 1, 2, 2.
        let mut masked = vec![0; 35];
        masked[0] = MASK;
        masked[1] = 7;
        masked[33] = 0x21;
        masked[34] = 2;
        assert_eq!(table(&masked, &mut lut).unwrap(), (2, 35));
        assert_eq!(&lut[..4], &[0x0100, 0x0100, 0x0201, 0x0202]);
        for end in 1..masked.len() {
            assert!(table(&masked[..end], &mut lut).is_err());
        }
        for bad in [0, 1, 3, 12, 0x12] {
            masked[34] = bad;
            assert!(table(&masked, &mut lut).is_err());
        }

        let mut dense = vec![0x88; 129];
        dense[0] = DENSE;
        assert_eq!(table(&dense, &mut lut).unwrap(), (8, 129));
        for end in 1..dense.len() {
            assert!(table(&dense[..end], &mut lut).is_err());
        }
        for bad in [0, 0x78, 0x98, 0xc8] {
            dense[128] = bad;
            assert!(table(&dense, &mut lut).is_err());
        }
    }

    #[test]
    fn four_stream_padding_and_boundaries() -> Result<()> {
        // Each of four streams needs 65 bits. Six bytes give the first
        // three stream sizes, and each final byte must have seven zero bits.
        let src = [0, 1].repeat(130);
        let mut wire = Vec::new();
        assert!(encode_bytes(&src, src.len(), &mut wire));
        assert_eq!(&wire[..9], &[1, 0, 1, 9, 0, 9, 0, 9, 0]);
        let mut out = [MaybeUninit::uninit(); 260];
        decode(&wire, 2080, &mut out)?;
        for end in 0..wire.len() {
            assert!(decode(&wire[..end], 2080, &mut out).is_err());
        }
        for stream in 0..4 {
            let mut bad = wire.clone();
            bad[9 + 9 * stream + 8] |= 1;
            assert!(decode(&bad, 2080, &mut out).is_err());
        }
        for offset in [3, 5, 7] {
            for size in [0, 8, 10, 255] {
                let mut bad = wire.clone();
                bad[offset] = size;
                assert!(decode(&bad, 2080, &mut out).is_err());
            }
        }
        Ok(())
    }
}
