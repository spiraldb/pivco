// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Rank predicate pushdown over integer blocks.

use alloc::vec::Vec;
use core::mem::MaybeUninit;

use super::BlockReader;
use crate::bitmap_rans::DenseBitmap;
use crate::bitmap_rans::NodeBitmap;
use crate::codec::DecodeWorkspace;
use crate::codec::MAX_BM_BYTES;
use crate::codec::RankPredicate;
use crate::codec::root_only_decision;
use crate::error::Result;
use crate::simd::pack_64_bytes01;

impl BlockReader<'_> {
    /// Evaluates `pred` across this sliced view by walking ONLY the `O(depth)`
    /// spine of each block's wavelet tree (never decoding sibling subtrees or `raw_bits`),
    /// optionally negating (`NotEq`, `Gte`, `Gt`).
    ///
    /// Returns LSB-first packed bitmask bytes of length at least `self.len.div_ceil(8)`, with
    /// trailing bits above `self.len` cleared to zero.
    pub fn evaluate_spine_predicate(&self, pred: RankPredicate, negate: bool) -> Result<Vec<u8>> {
        if self.len == 0 {
            return Ok(Vec::new());
        }
        let block_values = self.block_values();
        let offset = usize::from(self.offset);
        let total_end = offset + self.len;
        let num_blocks = self.num_blocks();
        let xor_u64 = if negate { !0u64 } else { 0u64 };

        // Fast root-level special case: when `offset == 0` and the predicate is decided purely by
        // the root node's bitmap, copy/invert the root bitmap bytes straight into packed bits
        // without byte-expansion or SIMD merge.
        if offset == 0
            && let Some(root_invert) = root_only_decision(self.tree.tree(), pred)
        {
            let invert_bits = root_invert ^ negate;
            let out_bytes_len = self.len.div_ceil(8);
            let mut packed_out = Vec::with_capacity(out_bytes_len);
            let mut bm_scratch = [MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
            let mut written_bits = 0usize;

            for block_idx in 0..num_blocks {
                let block_len = self.block_len(block_idx);
                let copy_bits = (self.len - written_bits).min(block_len);
                let copy_bytes = copy_bits.div_ceil(8);

                let block_tree_bytes = self.block_tree_slice(block_idx);
                let mut cursor = 0usize;
                let bm =
                    NodeBitmap::read(block_tree_bytes, &mut cursor, block_len, &mut bm_scratch)?;

                // SAFETY: `bm_scratch` was just initialized by `NodeBitmap::read` for `bm`.
                match unsafe { bm.into_dense(&mut bm_scratch, block_len) } {
                    DenseBitmap::AllZero => {
                        packed_out.resize(
                            packed_out.len() + copy_bytes,
                            if invert_bits { 0xFF } else { 0x00 },
                        );
                    }
                    DenseBitmap::AllOne => {
                        packed_out.resize(
                            packed_out.len() + copy_bytes,
                            if invert_bits { 0x00 } else { 0xFF },
                        );
                    }
                    DenseBitmap::Bytes(s) => {
                        if invert_bits {
                            for &b in &s[..copy_bytes] {
                                packed_out.push(!b);
                            }
                        } else {
                            packed_out.extend_from_slice(&s[..copy_bytes]);
                        }
                    }
                }
                written_bits += copy_bits;
            }
            let rem_bits = self.len & 7;
            if rem_bits != 0
                && let Some(last) = packed_out.last_mut()
            {
                *last &= (1u8 << rem_bits) - 1;
            }
            return Ok(packed_out);
        }

        // General spine-walking path (`O(depth)` merges along a single path), writing packed `u64`
        // little-endian words directly into a byte vector.
        let mut ws = DecodeWorkspace::for_tree(self.tree.tree(), block_values);
        let mut packed_out = Vec::with_capacity(self.len.div_ceil(64) * 8);
        let mut bit_acc = 0u64;
        let mut acc_bits = 0usize;

        for block_idx in 0..num_blocks {
            let block_abs_start = block_idx * block_values;
            let in_block_start = if block_idx == 0 { offset } else { 0 };
            let in_block_end = (total_end - block_abs_start).min(block_values);

            let block_len = self.block_len(block_idx);
            let block_tree_bytes = self.block_tree_slice(block_idx);
            let block01 =
                ws.eval_spine_block(self.tree.tree(), block_len, pred, block_tree_bytes)?;
            let slice01 = &block01[in_block_start..in_block_end];

            let mut i = 0usize;
            if acc_bits != 0 {
                let need = (64 - acc_bits).min(slice01.len());
                for &b in &slice01[..need] {
                    if (b != 0) ^ negate {
                        bit_acc |= 1u64 << acc_bits;
                    }
                    acc_bits += 1;
                }
                i = need;
                if acc_bits == 64 {
                    packed_out.extend_from_slice(&bit_acc.to_le_bytes());
                    bit_acc = 0;
                    acc_bits = 0;
                }
            }
            if acc_bits == 0 {
                while i + 64 <= slice01.len() {
                    let w = pack_64_bytes01(&slice01[i..i + 64]) ^ xor_u64;
                    packed_out.extend_from_slice(&w.to_le_bytes());
                    i += 64;
                }
            }
            while i < slice01.len() {
                if (slice01[i] != 0) ^ negate {
                    bit_acc |= 1u64 << acc_bits;
                }
                acc_bits += 1;
                i += 1;
            }
        }
        if acc_bits > 0 {
            let trailing_bytes = acc_bits.div_ceil(8);
            packed_out.extend_from_slice(&bit_acc.to_le_bytes()[..trailing_bytes]);
        }

        Ok(packed_out)
    }
}
