// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Integer decode: block symbols from the symbol codec, then `BASE[sym] | raw`.

#![expect(clippy::cast_possible_truncation)]

use core::mem::MaybeUninit;

use super::BlockReader;
use super::pow2_bin::BASE_TABLE;
use super::pow2_bin::EBITS_TABLE;
use super::pow2_bin::raw_bits_of;
use super::simd::decode_pow2_values_into;
use super::simd::has_pow2_values_kernel;
use super::simd::pow2_values_kernel_is_bounded;
use super::simd::reconstruct_pow2_values_prefix;
use super::simd::sum_pow2_raw_bits;
use crate::bitmap_rans::scratch_as_init;
use crate::codec::DecodeWorkspace;
use crate::codec::MAX_BM_BYTES;
use crate::codec::decode_symbol_at_inner;
use crate::codec::prefix_weight_sum;
use crate::error::Result;
use crate::error::pivco_ensure;
use crate::simd::map_into;

/// Maximum `ebits` where `(bit_pos & 7) + ebits <= 64` holds for every byte-unaligned `u64` load.
const FAST_EXTRA_MAX_EBITS: u8 = 57;

/// Values rebuilt per SIMD pass before conversion to the output type (`2 KiB` of `u64`).
const POW2_VALUES_CHUNK: usize = 256;

#[inline]
fn read_raw_bits_tail(raw_bytes: &[u8], byte_idx: usize) -> u64 {
    let mut word = 0u64;
    if byte_idx < raw_bytes.len() {
        for (i, &byte) in raw_bytes[byte_idx..].iter().take(8).enumerate() {
            word |= u64::from(byte) << (i * 8);
        }
    }
    word
}

#[inline]
fn read_raw_bits_fast(raw_bytes: &[u8], bit_pos: usize, eb: u8) -> u64 {
    let byte_idx = bit_pos >> 3;
    let word = if byte_idx + 8 <= raw_bytes.len() {
        // SAFETY: `byte_idx + 8 <= raw_bytes.len()` holds by the branch condition.
        unsafe {
            raw_bytes
                .as_ptr()
                .add(byte_idx)
                .cast::<u64>()
                .read_unaligned()
        }
        .to_le()
    } else {
        read_raw_bits_tail(raw_bytes, byte_idx)
    };
    let mask = (1u64 << eb) - 1;
    (word >> (bit_pos & 7)) & mask
}

/// Reads a `Pow2-Bin` raw field of up to `62` bits from `raw_bytes` at `bit_pos` using a single
/// little-endian `u128` load (clamped at the end of `raw_bytes`).
#[inline]
fn read_raw_bits_wide(raw_bytes: &[u8], bit_pos: usize, eb: u8) -> u64 {
    let byte_idx = bit_pos >> 3;
    let word = if byte_idx + 16 <= raw_bytes.len() {
        // SAFETY: `byte_idx + 16 <= raw_bytes.len()` holds by the branch condition.
        unsafe {
            raw_bytes
                .as_ptr()
                .add(byte_idx)
                .cast::<u128>()
                .read_unaligned()
        }
        .to_le()
    } else if byte_idx < raw_bytes.len() {
        let mut buf = [0u8; 16];
        let avail = raw_bytes.len() - byte_idx;
        buf[..avail].copy_from_slice(&raw_bytes[byte_idx..]);
        u128::from_le_bytes(buf)
    } else {
        0
    };
    ((word >> (bit_pos & 7)) as u64) & ((1u64 << eb) - 1)
}

impl BlockReader<'_> {
    /// Decodes elements `[in_block_start..in_block_end)` of `block_idx` directly into `dst_slice`,
    /// applying `map_out` to each reconstructed `u64` value in register.
    pub fn decode_range_into<Out, F>(
        &self,
        block_idx: usize,
        in_block_start: usize,
        in_block_end: usize,
        ws: &mut DecodeWorkspace,
        dst_slice: &mut [MaybeUninit<Out>],
        map_out: F,
    ) -> Result<()>
    where
        Out: Copy,
        F: Copy + Fn(u64) -> Out,
    {
        let copy_len = in_block_end - in_block_start;
        debug_assert_eq!(dst_slice.len(), copy_len);
        if copy_len == 0 {
            return Ok(());
        }

        let block_len = self.block_len(block_idx);
        pivco_ensure!(
            in_block_end <= block_len,
            "Pivco decode range {in_block_end} exceeds block_len {block_len}"
        );

        let block_tree_bytes = self.block_tree_slice(block_idx);
        let syms = ws.decode_block_symbols(self.tree.tree(), block_len, block_tree_bytes)?;
        let target_syms = &syms[in_block_start..in_block_end];

        if !self.tree.has_extra_bits() {
            map_into(dst_slice, target_syms, map_out);
            return Ok(());
        }

        let raw_bytes = self.block_raw_slice(block_idx);
        let start_bit_pos = sum_pow2_raw_bits(&syms[..in_block_start]);
        // The one-pass kernel masks its raw loads, so it can run before the length check.
        if let Some(end_bit_pos) = decode_pow2_values_into(
            self.tree.max_ebits(),
            target_syms,
            raw_bytes,
            start_bit_pos,
            dst_slice,
            map_out,
        ) {
            let total_block_bits = end_bit_pos + sum_pow2_raw_bits(&syms[in_block_end..block_len]);
            pivco_ensure!(
                total_block_bits.div_ceil(8) <= raw_bytes.len(),
                "Truncated Pivco raw_bits for block {block_idx}: need {} bytes, have {}",
                total_block_bits.div_ceil(8),
                raw_bytes.len()
            );
            return Ok(());
        }
        let mut bit_pos = start_bit_pos;
        let end_bit_pos = bit_pos + sum_pow2_raw_bits(target_syms);
        let total_block_bits = end_bit_pos + sum_pow2_raw_bits(&syms[in_block_end..block_len]);
        pivco_ensure!(
            total_block_bits.div_ceil(8) <= raw_bytes.len(),
            "Truncated Pivco raw_bits for block {block_idx}: need {} bytes, have {}",
            total_block_bits.div_ceil(8),
            raw_bytes.len()
        );

        if self.tree.max_ebits() <= FAST_EXTRA_MAX_EBITS && has_pow2_values_kernel() {
            // An unbounded kernel loads 8 bytes at each raw field's starting byte, so fields
            // starting in the last 8 bytes of `raw_bytes` go to the scalar reader. Offsets only
            // grow, so walk back from the end to the last field with raw bits inside that limit.
            // Values without raw bits load nothing, so they never stop the walk early.
            let mut kernel_end = target_syms.len();
            if !pow2_values_kernel_is_bounded() {
                let load_limit = raw_bytes.len().saturating_sub(8) * 8;
                let has_room = raw_bytes.len() >= 8;
                let mut next_offset = end_bit_pos;
                while kernel_end > 0 {
                    let eb = usize::from(raw_bits_of(target_syms[kernel_end - 1]));
                    let offset = next_offset - eb;
                    if eb > 0 && has_room && offset <= load_limit {
                        break;
                    }
                    next_offset = offset;
                    kernel_end -= 1;
                }
            }

            // Rebuild values into a small `u64` buffer, then convert them into the caller's type
            // while the buffer is still in L1.
            let mut values = [0u64; POW2_VALUES_CHUNK];
            for (chunk_idx, (dst_chunk, sym_chunk)) in dst_slice
                .chunks_mut(POW2_VALUES_CHUNK)
                .zip(target_syms.chunks(POW2_VALUES_CHUNK))
                .enumerate()
            {
                let values = &mut values[..sym_chunk.len()];
                let chunk_start = chunk_idx * POW2_VALUES_CHUNK;
                let kernel_len = kernel_end.saturating_sub(chunk_start).min(sym_chunk.len());
                // SAFETY: `values` holds `sym_chunk.len()` entries and no symbol has more than
                // `max_ebits` raw bits. Either the kernel is bounded, or the walk above, which
                // sums `raw_bits_of` as the kernel does, puts every raw field with raw bits before
                // `kernel_end` at or below the load limit. `bit_pos` is the offset of
                // `sym_chunk[0]`.
                let (done, next_bit_pos) = unsafe {
                    reconstruct_pow2_values_prefix(
                        self.tree.max_ebits(),
                        &sym_chunk[..kernel_len],
                        raw_bytes,
                        bit_pos,
                        values,
                    )
                };
                bit_pos = next_bit_pos;
                for (value, &s) in values[done..].iter_mut().zip(&sym_chunk[done..]) {
                    let sym_idx = usize::from(s);
                    let eb = EBITS_TABLE[sym_idx];
                    *value = if eb == 0 {
                        BASE_TABLE[sym_idx]
                    } else {
                        BASE_TABLE[sym_idx] | read_raw_bits_fast(raw_bytes, bit_pos, eb)
                    };
                    bit_pos += usize::from(eb);
                }
                map_into(dst_chunk, values, map_out);
            }
        } else if self.tree.max_ebits() <= FAST_EXTRA_MAX_EBITS {
            for (dst, &s) in dst_slice.iter_mut().zip(target_syms) {
                let sym_idx = usize::from(s);
                let eb = EBITS_TABLE[sym_idx];
                let raw = read_raw_bits_fast(raw_bytes, bit_pos, eb);
                bit_pos += usize::from(eb);
                dst.write(map_out(BASE_TABLE[sym_idx] | raw));
            }
        } else {
            let count = target_syms.len();
            let sym_ptr = target_syms.as_ptr();
            let raw_ptr = raw_bytes.as_ptr();
            let out_ptr = dst_slice.as_mut_ptr();
            let mut i = 0usize;
            // 4 fields of `<= 62` bits span at most `((7 + 3 * 62) >> 3) + 16 = 40 <= 48` bytes.
            while i + 4 <= count && (bit_pos >> 3) + 48 <= raw_bytes.len() {
                // SAFETY: `i + 4 <= count == dst_slice.len()` and
                // `(bit_pos >> 3) + 48 <= raw_bytes.len()`. Every `EBITS_TABLE` entry is `<= 62`,
                // so `(p3 >> 3) + 16 <= (p0 >> 3) + 40 <= raw_bytes.len()`.
                unsafe {
                    let sw = sym_ptr.add(i).cast::<u32>().read_unaligned().to_le();
                    if (sw & 0xE0E0_E0E0) == 0 {
                        (*out_ptr.add(i)).write(map_out(u64::from(sw & 0xFF)));
                        (*out_ptr.add(i + 1)).write(map_out(u64::from((sw >> 8) & 0xFF)));
                        (*out_ptr.add(i + 2)).write(map_out(u64::from((sw >> 16) & 0xFF)));
                        (*out_ptr.add(i + 3)).write(map_out(u64::from(sw >> 24)));
                        i += 4;
                        continue;
                    }
                    let s0 = (sw & 0xFF) as usize;
                    let s1 = ((sw >> 8) & 0xFF) as usize;
                    let s2 = ((sw >> 16) & 0xFF) as usize;
                    let s3 = (sw >> 24) as usize;

                    let e0 = EBITS_TABLE[s0];
                    let e1 = EBITS_TABLE[s1];
                    let e2 = EBITS_TABLE[s2];
                    let e3 = EBITS_TABLE[s3];

                    let e01 = usize::from(e0) + usize::from(e1);
                    let e23 = usize::from(e2) + usize::from(e3);

                    let p0 = bit_pos;
                    let p1 = p0 + usize::from(e0);
                    let p2 = p0 + e01;
                    let p3 = p2 + usize::from(e2);
                    bit_pos = p0 + e01 + e23;

                    let w0 = raw_ptr.add(p0 >> 3).cast::<u128>().read_unaligned().to_le();
                    let w1 = raw_ptr.add(p1 >> 3).cast::<u128>().read_unaligned().to_le();
                    let w2 = raw_ptr.add(p2 >> 3).cast::<u128>().read_unaligned().to_le();
                    let w3 = raw_ptr.add(p3 >> 3).cast::<u128>().read_unaligned().to_le();

                    let r0 = ((w0 >> (p0 & 7)) as u64) & ((1u64 << e0) - 1);
                    let r1 = ((w1 >> (p1 & 7)) as u64) & ((1u64 << e1) - 1);
                    let r2 = ((w2 >> (p2 & 7)) as u64) & ((1u64 << e2) - 1);
                    let r3 = ((w3 >> (p3 & 7)) as u64) & ((1u64 << e3) - 1);

                    (*out_ptr.add(i)).write(map_out(BASE_TABLE[s0] | r0));
                    (*out_ptr.add(i + 1)).write(map_out(BASE_TABLE[s1] | r1));
                    (*out_ptr.add(i + 2)).write(map_out(BASE_TABLE[s2] | r2));
                    (*out_ptr.add(i + 3)).write(map_out(BASE_TABLE[s3] | r3));
                }
                i += 4;
            }
            while i < count {
                let sym_idx = usize::from(target_syms[i]);
                let eb = EBITS_TABLE[sym_idx];
                let raw = if eb > 0 {
                    read_raw_bits_wide(raw_bytes, bit_pos, eb)
                } else {
                    0
                };
                bit_pos += usize::from(eb);
                dst_slice[i].write(map_out(BASE_TABLE[sym_idx] | raw));
                i += 1;
            }
        }

        Ok(())
    }

    /// Decodes a single unsigned integer value at `(block_idx, pos_in_block)` with zero heap
    /// allocation and zero upfront stack `memset`.
    /// Walks the wavelet tree top-down in `O(depth)` without decoding the rest of the block.
    pub fn decode_value_at(&self, block_idx: usize, pos_in_block: usize) -> Result<u64> {
        let block_len = self.block_len(block_idx);
        pivco_ensure!(
            pos_in_block < block_len,
            "Pivco point access pos_in_block {pos_in_block} >= block_len {block_len}"
        );

        let block_tree_bytes = self.block_tree_slice(block_idx);
        let mut bm_scratch = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];

        if !self.tree.has_extra_bits() {
            let (sym, _) = decode_symbol_at_inner(
                self.tree.tree(),
                block_tree_bytes,
                block_len,
                pos_in_block,
                &mut bm_scratch,
                None,
            )?;
            return Ok(BASE_TABLE[usize::from(sym)]);
        }

        let mut root_cache_buf = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
        let mut root_header_cursor = 0usize;
        let mut root_body_cursor = 0usize;
        let mut root_n_right = 0usize;
        let (sym, cached_root) = decode_symbol_at_inner(
            self.tree.tree(),
            block_tree_bytes,
            block_len,
            pos_in_block,
            &mut bm_scratch,
            Some((
                &mut root_cache_buf,
                &mut root_header_cursor,
                &mut root_body_cursor,
                &mut root_n_right,
            )),
        )?;
        let sym_idx = usize::from(sym);
        let eb = EBITS_TABLE[sym_idx];
        if eb == 0 {
            return Ok(BASE_TABLE[sym_idx]);
        }

        let bit_pos = if pos_in_block == 0 {
            0usize
        } else {
            let root_cached = cached_root.then(|| {
                let nbytes = block_len.div_ceil(8);
                (
                    // SAFETY: `cached_root` is true only after the root's rANS bitmap was decoded
                    // into `root_cache_buf[..nbytes]`.
                    unsafe { scratch_as_init(&root_cache_buf, nbytes) },
                    root_header_cursor,
                    root_body_cursor,
                    root_n_right,
                )
            });
            prefix_weight_sum(
                self.tree.tree(),
                self.tree.raw_widths(),
                block_len,
                pos_in_block,
                root_cached,
                block_tree_bytes,
                &mut bm_scratch,
            )?
        };

        let raw_bytes = self.block_raw_slice(block_idx);
        pivco_ensure!(
            (bit_pos + usize::from(eb)).div_ceil(8) <= raw_bytes.len(),
            "Truncated Pivco raw_bits for block {block_idx}: need {} bytes, have {}",
            (bit_pos + usize::from(eb)).div_ceil(8),
            raw_bytes.len()
        );
        let raw = if self.tree.max_ebits() <= FAST_EXTRA_MAX_EBITS && eb <= FAST_EXTRA_MAX_EBITS {
            read_raw_bits_fast(raw_bytes, bit_pos, eb)
        } else {
            read_raw_bits_wide(raw_bytes, bit_pos, eb)
        };

        Ok(BASE_TABLE[sym_idx] | raw)
    }
}
