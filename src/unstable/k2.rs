// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Based on pivco-huffman 16b48fcf, src/pivco_k2.c

//! Bit-context tANS. Each lookup emits a byte. Its high bits select the next table
//! in that lane, so independent lanes must be contiguous runs of bitmap bytes.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::mem::MaybeUninit;
use core::ptr;
use core::sync::atomic::{AtomicPtr, Ordering};

use crate::Result;
use crate::bytes::log2_f64;
use crate::error::pivco_ensure;

const MIN_BYTES: usize = 128;
const MAX_BYTES: usize = 32_768;
const LOG: u32 = 10;
const SIZE: usize = 1 << LOG;
const LANES: usize = 8;
const OVERHEAD: usize = 2 + LANES * LOG as usize / 8;
const PROB: [u32; 4] = [4, 32, 96, 124];

struct Tables {
    // A single lookup by (context << LOG) | state.
    decode: Vec<u32>,
    encode: Vec<Table>,
}

struct Table {
    states: [u16; SIZE],
    // (delta for bit count, offset in states)
    encode: [(u32, i32); 256],
}

impl Table {
    fn build(prob: &[u32; 4], carry: usize, decode: &mut [u32]) -> Self {
        // The denominator is 128^8. A slot for every symbol avoids escapes.
        let mut freq = [0u32; 256];
        for (sym, f) in freq.iter_mut().enumerate() {
            let mut c = carry;
            let mut w = 1u64;
            for j in 0..8 {
                let bit = (sym >> j) & 1;
                let p = prob[c];
                w *= u64::from(if bit == 1 { p } else { 128 - p });
                c = (c >> 1) | (bit << 1);
            }
            *f = ((w >> (56 - LOG)) as u32).max(1);
        }
        let mut delta = SIZE as i32 - freq.iter().sum::<u32>() as i32;
        while delta != 0 {
            let mut big = 0;
            for i in 1..256 {
                if freq[i] > freq[big] {
                    big = i;
                }
            }
            let change = delta.max(1 - freq[big] as i32);
            freq[big] = (freq[big] as i32 + change) as u32;
            delta -= change;
        }

        let mut table = Self {
            states: [0; SIZE],
            encode: [(0, 0); 256],
        };
        let mut pos = 0;
        let mut start = [0usize; 256];
        let mut total = 0;
        for (sym, &f) in freq.iter().enumerate() {
            start[sym] = total;
            let bits = LOG - (f - 1).max(1).ilog2();
            table.encode[sym] = ((bits << 16) - (f << bits), total as i32 - f as i32);
            total += f as usize;
            for _ in 0..f {
                decode[pos] = sym as u32;
                pos = (pos + 643) & (SIZE - 1);
            }
        }
        for (i, entry) in decode.iter_mut().enumerate() {
            let sym = *entry as usize;
            let x = freq[sym];
            freq[sym] += 1;
            let bits = LOG - x.ilog2();
            let base = (x << bits) - SIZE as u32;
            let next_context = *entry >> 6;
            // Byte in bits 0..8, next state and context in 8..20,
            // number of bits to consume in 28..32.
            debug_assert!(base + (1 << bits) <= SIZE as u32);
            *entry |= (bits << 28) | ((base | (next_context << LOG)) << 8);
            table.states[start[sym]] = (i + SIZE) as u16;
            start[sym] += 1;
        }
        table
    }
}

// Each recipe lazily owns four context tables, shared by all threads.
static CACHE: [AtomicPtr<Tables>; 256] = [const { AtomicPtr::new(ptr::null_mut()) }; 256];

fn tables(recipe: u8) -> &'static Tables {
    let ptr = CACHE[usize::from(recipe)].load(Ordering::Acquire);
    // SAFETY: The slot is published once and never freed or mutated.
    if let Some(t) = unsafe { ptr.as_ref() } {
        return t;
    }
    init_tables(recipe)
}

#[cold]
fn init_tables(recipe: u8) -> &'static Tables {
    let prob = core::array::from_fn(|i| PROB[(usize::from(recipe) >> (2 * i)) & 3]);
    let mut decode = alloc::vec![0; 4 * SIZE];
    let encode = decode
        .as_chunks_mut::<SIZE>()
        .0
        .iter_mut()
        .enumerate()
        .map(|(c, entries)| Table::build(&prob, c, entries))
        .collect();
    let new = Box::into_raw(Box::new(Tables { decode, encode }));
    let winner = match CACHE[usize::from(recipe)].compare_exchange(
        ptr::null_mut(),
        new,
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        Ok(_) => new,
        Err(existing) => {
            // SAFETY: The losing allocation was never shared with another thread.
            drop(unsafe { Box::from_raw(new) });
            existing
        }
    };
    // SAFETY: The winner's box was published once for the lifetime of the process.
    unsafe { &*winner }
}

// Count up to 64 transitions at once, starting in context zero.
#[inline]
fn context_counts(src: &[u8]) -> [[u32; 2]; 4] {
    // Every count includes x, so zero-padding a partial word has no effect.
    let mut ones = 0;
    let mut adjacent = 0;
    let mut separated = 0;
    let mut triples = 0;
    let mut last = 0u64;
    let mut add = |x: u64| {
        let prev = (x << 1) | (last >> 63);
        ones += x.count_ones();
        adjacent += (x & prev).count_ones();

        let prior = (x << 2) | (last >> 62);
        separated += (x & prior).count_ones();
        triples += (x & prev & prior).count_ones();
        last = x;
    };
    let (words, tail) = src.as_chunks::<8>();
    for &word in words {
        add(u64::from_le_bytes(word));
    }
    if !tail.is_empty() {
        let mut word = [0; 8];
        word[..tail.len()].copy_from_slice(tail);
        add(u64::from_le_bytes(word));
    }
    // The previous bits start at zero and exclude the last one or two bits.
    let end = u32::from(src.last().copied().unwrap_or_default());
    let n = src.len() as u32 * 8;
    let previous = ones - (end >> 7);
    let pair = |total, n1| [total - n1, n1];
    let prior = previous - ((end >> 6) & 1);
    let both = adjacent - ((end >> 6) & (end >> 7));
    [
        pair(
            n - previous - (prior - both),
            ones - adjacent - (separated - triples),
        ),
        pair(prior - both, separated - triples),
        pair(previous - both, adjacent - triples),
        pair(both, triples),
    ]
}

// Estimate a recipe over one continuous stream. Actual coding resets the
// context at lane boundaries, so the estimate only skips unlikely wins.
fn price(src: &[u8]) -> (u8, usize) {
    let counts = context_counts(src);
    let costs = PROB.map(|p| {
        [
            7. - log2_f64(f64::from(128 - p)),
            7. - log2_f64(f64::from(p)),
        ]
    });
    let mut recipe = 0;
    let mut cost = 0.;
    for (i, &[zeros, ones]) in counts.iter().enumerate() {
        let mut best = f64::MAX;
        let mut index = 0;
        for (j, &[zero, one]) in costs.iter().enumerate() {
            let bits = f64::from(ones) * one + f64::from(zeros) * zero;
            if bits < best {
                best = bits;
                index = j;
            }
        }
        recipe |= index << (i * 2);
        cost += best;
    }
    (recipe as u8, cost as usize / 8)
}

/// Each of eight lanes owns a contiguous run of bytes and starts in context zero.
/// Append the recipe, bitstream and stop bit only when they fit.
pub(super) fn encode(src: &[u8], limit: usize, out: &mut Vec<u8>) -> bool {
    if !(MIN_BYTES..=MAX_BYTES).contains(&src.len()) || limit < OVERHEAD {
        return false;
    }
    let limit = limit.min(OVERHEAD + src.len() * LOG as usize / 8);
    let (recipe, est) = price(src);
    if est * 85 > limit * 100 {
        return false;
    }
    let start = out.len();
    // One extra stripe (80 bits) and a speculative eight-byte store.
    out.resize(start + limit + 10 + 8, 0);
    out[start] = recipe;
    let size = put_bytes(src, &tables(recipe).encode, &mut out[start + 1..], limit);
    out.truncate(start + size);
    size != 0
}

fn put_bytes(src: &[u8], tables: &[Table], dst: &mut [u8], limit: usize) -> usize {
    let stride = src.len().div_ceil(LANES);
    let mut states = [SIZE as u32; LANES];
    let mut word = 0u64;
    let mut used = 0;
    let mut pos = 0;
    // Each group contributes <= 40 bits plus <= 7 from the previous
    // group. Keep only the complete bytes of each overlapping store.
    let flush = |pos: &mut usize, word: &mut u64, used: &mut u32, dst: &mut [u8]| {
        dst[*pos..*pos + 8].copy_from_slice(&word.to_le_bytes());
        *pos += *used as usize / 8;
        *word >>= *used & !7;
        *used &= 7;
    };
    for j in (0..stride).rev() {
        for lane in (0..LANES).rev() {
            let i = lane * stride + j;
            if i >= src.len() {
                continue;
            }
            let carry = if j == 0 { 0 } else { src[i - 1] >> 6 };
            let table = &tables[usize::from(carry)];
            let (delta, offset) = table.encode[usize::from(src[i])];
            let x = states[lane];
            let bits = (x + delta) >> 16;
            word |= u64::from(x & ((1 << bits) - 1)) << used;
            used += bits;
            states[lane] = u32::from(table.states[((x >> bits) as i32 + offset) as usize]);
            if lane.is_multiple_of(4) {
                flush(&mut pos, &mut word, &mut used, dst);
            }
        }
        if pos + OVERHEAD > limit {
            return 0;
        }
    }
    for (lane, &s) in states.iter().enumerate().rev() {
        word |= u64::from(s & (SIZE as u32 - 1)) << used;
        used += LOG;
        if lane.is_multiple_of(4) {
            flush(&mut pos, &mut word, &mut used, dst);
        }
    }
    dst[pos] = (word | (1 << used)) as u8;
    pos + 2
}

struct Reader<'a> {
    bytes: &'a [u8],
    left: usize,
}

impl Reader<'_> {
    // The 56 bits guaranteed before the cursor cover four 10-bit transitions.
    // Rotate the window once to index it with absolute bit offsets modulo 64.
    #[inline]
    fn advance(&mut self, entries: [u32; 4]) -> Result<[usize; 4]> {
        let start = (self.left / 8).saturating_sub(7);
        let bytes = self.bytes[start..]
            .first_chunk::<8>()
            .unwrap_or_else(|| unreachable!());
        let word = u64::from_le_bytes(*bytes).rotate_left((start * 8) as u32);
        let mut left = self.left;
        let next = entries.map(|entry| {
            let n = entry >> 28;
            left = left.wrapping_sub(n as usize);
            let value = word.rotate_right(left as u32) as u32 & ((1 << n) - 1);
            (((entry >> 8) & 0xfff) + value) as usize
        });
        // Wrapping means the group consumed more bits than remained.
        pivco_ensure!(left <= self.left, "Truncated K2 bitstream");
        self.left = left;
        Ok(next)
    }
}

pub(super) fn decode(payload: &[u8], len: usize, scratch: &mut [MaybeUninit<u8>]) -> Result<()> {
    let n = len.div_ceil(8);
    pivco_ensure!(
        (MIN_BYTES..=MAX_BYTES).contains(&n) && n <= scratch.len(),
        "Invalid K2 bitmap length"
    );
    pivco_ensure!(
        (OVERHEAD..=OVERHEAD + n * LOG as usize / 8).contains(&payload.len()),
        "Invalid K2 payload length"
    );
    let last = payload[payload.len() - 1];
    pivco_ensure!(last != 0, "Missing K2 terminator");
    let bytes = &payload[1..];
    let left = (bytes.len() - 1) * 8 + last.ilog2() as usize;
    let mut reader = Reader { bytes, left };
    let table = &tables(payload[0]).decode;
    let stride = n.div_ceil(LANES);
    let mut states = [0usize; LANES];
    states[..4].copy_from_slice(&reader.advance([LOG << 28; 4])?);
    states[4..].copy_from_slice(&reader.advance([LOG << 28; 4])?);
    // At least 128 bytes guarantee seven complete lanes and a nonempty eighth.
    for j in 0..stride {
        let mut e = [0; LANES];
        for lane in 0..7 {
            // SAFETY: Initially states are 10 bits. Each table entry's base plus
            // (1 << bits) - 1 stays in its target context's 1024-entry table.
            e[lane] = unsafe { *table.get_unchecked(states[lane]) };
            // SAFETY: The first seven lanes are complete, j < stride.
            unsafe { scratch.get_unchecked_mut(lane * stride + j) }.write(e[lane] as u8);
        }
        // Preserve lane 7's terminal state through any missing rounds.
        let i = 7 * stride + j;
        if i < n {
            // SAFETY: The same state invariant holds for lane 7.
            e[7] = unsafe { *table.get_unchecked(states[7]) };
            scratch[i].write(e[7] as u8);
        } else {
            e[7] = (states[7] as u32) << 8;
        }
        let lo = reader.advance([e[0], e[1], e[2], e[3]])?;
        let hi = reader.advance([e[4], e[5], e[6], e[7]])?;
        states[..4].copy_from_slice(&lo);
        states[4..].copy_from_slice(&hi);
    }
    pivco_ensure!(
        reader.left == 0 && states.iter().all(|s| s & (SIZE - 1) == 0),
        "Invalid K2 terminal state"
    );
    if !len.is_multiple_of(8) {
        // SAFETY: The final partial byte is in lane 7 and was initialized above.
        let last = unsafe { scratch[n - 1].assume_init() };
        pivco_ensure!(last >> (len % 8) == 0, "Nonzero K2 padding");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn context_counts_match_bitwise_reference() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(916);
        for n in (1..=17).chain([127, 128, 129, MAX_BYTES]) {
            let mut bytes: Vec<u8> = (0..n).map(|_| rng.random()).collect();
            for end in 0..4 {
                bytes[n - 1] = (bytes[n - 1] & 63) | (end << 6);
                let mut expected = [[0; 2]; 4];
                let mut context = 0;
                for &byte in &bytes {
                    for i in 0..8 {
                        let bit = usize::from((byte >> i) & 1);
                        expected[context][bit] += 1;
                        context = (context >> 1) | (bit << 1);
                    }
                }
                assert_eq!(context_counts(&bytes), expected);
            }
        }
    }

    #[test]
    fn reverse_window_matches_reference() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(5548);
        let data: [u8; 32] = rng.random();
        for length in 8..=32 {
            let bytes = &data[..length];
            for end in 0..8 * length {
                for _ in 0..32 {
                    let mut left = end;
                    let mut reader = Reader { bytes, left };
                    let entries: [u32; 4] = core::array::from_fn(|_| {
                        (rng.random_range(0..=10u32) << 28) | (rng.random::<u32>() & 0x0fff_ffff)
                    });
                    let actual = reader.advance(entries);
                    let mut expected = [0usize; 4];
                    let mut bad = false;
                    for (slot, &entry) in expected.iter_mut().zip(&entries) {
                        let bits = (entry >> 28) as usize;
                        if bits > left {
                            bad = true;
                            break;
                        }
                        left -= bits;
                        *slot = ((entry >> 8) & 4095) as usize;
                        for i in 0..bits {
                            *slot +=
                                usize::from((data[(left + i) / 8] >> ((left + i) % 8)) & 1) << i;
                        }
                    }
                    if bad {
                        assert!(actual.is_err());
                    } else {
                        assert_eq!(actual.expect("valid transitions"), expected);
                        assert_eq!(reader.left, left);
                    }
                }
            }
        }
    }

    #[test]
    fn k2_roundtrip_miri() -> Result<()> {
        for n in crate::tests::sizes(
            (128usize..=144).chain([4095, 4096, 32_767, 32_768]),
            &[128, 129],
        ) {
            for tail in crate::tests::sizes(0..8, &[0, 7]) {
                let len = n * 8 - tail;
                let mut bitmap: Vec<_> = (0..n).map(|i| (i * 131 + 19) as u8).collect();
                bitmap[n - 1] &= u8::MAX >> tail;
                let mut payload = vec![99];
                assert!(encode(&bitmap, usize::MAX, &mut payload));
                let mut out = vec![MaybeUninit::uninit(); n];
                decode(&payload[1..], len, &mut out)?;
                for (i, &b) in bitmap.iter().enumerate() {
                    // SAFETY: Successful decode initialized each output byte.
                    assert_eq!(unsafe { out[i].assume_init() }, b);
                }
                let mut other = vec![99];
                assert!(!encode(&bitmap, payload.len() - 2, &mut other));
                assert_eq!(other, [99]);
                assert!(encode(&bitmap, payload.len() - 1, &mut other));
                assert_eq!(other, payload);
                payload.pop();
                assert!(decode(&payload[1..], len, &mut out).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn k2_compressible_lanes_miri() -> Result<()> {
        for n in crate::tests::sizes([128, 129, 4096, MAX_BYTES], &[129]) {
            let runs: Vec<_> = (0..n)
                .map(|i| if i / 32 % 2 == 0 { 0 } else { 255 })
                .collect();
            for src in [vec![0; n], vec![255; n], runs] {
                let mut wire = Vec::new();
                assert!(encode(&src, n - 1, &mut wire));
                let mut out = vec![MaybeUninit::uninit(); n];
                let decoded = crate::unstable::Codec::K2.decode(&wire, 8 * n, &mut out)?;
                assert_eq!(decoded, src);
            }
        }
        Ok(())
    }

    #[test]
    fn k2_rejections_miri() -> Result<()> {
        let mut payload = Vec::new();
        assert!(!encode(&[0; 127], usize::MAX, &mut payload));
        assert!(!encode(&[0; 128], OVERHEAD - 1, &mut payload));
        assert!(encode(&[255; 128], 128, &mut payload));
        let mut out = [MaybeUninit::uninit(); 128];
        decode(&payload, 1024, &mut out)?;
        assert!(decode(&payload, 1023, &mut out).is_err());
        assert!(decode(&payload, 1016, &mut out).is_err());
        assert!(decode(&payload, 1024, &mut out[..127]).is_err());
        assert!(decode(&payload, usize::MAX, &mut out).is_err());
        for end in crate::tests::sizes(
            0..payload.len(),
            &[0, OVERHEAD - 1, OVERHEAD, payload.len() - 1],
        ) {
            assert!(decode(&payload[..end], 1024, &mut out).is_err());
        }
        payload.push(0);
        assert!(decode(&payload, 1024, &mut out).is_err());
        payload.insert(1, 0);
        payload.pop();
        assert!(decode(&payload, 1024, &mut out).is_err());
        // Re-initialization models the losing side of cache publication.
        assert!(ptr::eq(tables(payload[0]), init_tables(payload[0])));
        Ok(())
    }

    #[test]
    fn k2_all_recipes() -> Result<()> {
        let n = 137;
        let src: Vec<_> = (0..n).map(|i| (i * 131 + 19) as u8).collect();
        for recipe in 0..=255 {
            let tables = tables(recipe);
            // The unchecked lookups in decode rely on every transition
            // staying inside the next context, even for arbitrary input bits.
            assert_eq!(tables.decode.len(), 4 * SIZE);
            for &entry in &tables.decode {
                let bits = entry >> 28;
                let base = ((entry >> 8) & 0xfff) as usize;
                let context = usize::from(entry as u8 >> 6);
                assert!(bits <= LOG);
                assert_eq!(base / SIZE, context);
                assert!(base % SIZE + (1 << bits) <= SIZE);
            }
            let mut payload = vec![recipe; 256];
            let size = put_bytes(&src, &tables.encode, &mut payload[1..], 256);
            let mut out = vec![MaybeUninit::uninit(); n];
            decode(&payload[..size], 8 * n, &mut out)?;
            for (i, &b) in src.iter().enumerate() {
                // SAFETY: Successful decode initialized each output byte.
                assert_eq!(unsafe { out[i].assume_init() }, b);
            }
        }
        Ok(())
    }
}
