// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Rank predicate pushdown over integer blocks.

use alloc::vec::Vec;
use core::mem::MaybeUninit;

use super::BlockReader;
use crate::bytes::PackedBits;
use crate::codec::DecodeWorkspace;
use crate::codec::RankPredicate;
use crate::error::Result;
use crate::error::pivco_ensure;

impl BlockReader<'_> {
    /// Evaluates `pred` across this sliced view by walking ONLY the `O(depth)`
    /// spine of each block's wavelet tree (never decoding sibling subtrees or `raw_bits`),
    /// optionally negating (`NotEq`, `Gte`, `Gt`).
    ///
    /// Returns LSB-first packed bitmask bytes of length `self.len.div_ceil(8)`, with trailing
    /// bits above `self.len` cleared to zero. Use [`Self::evaluate_spine_predicate_into`] to
    /// reuse the workspace and output buffer across calls.
    pub fn evaluate_spine_predicate(&self, pred: RankPredicate, negate: bool) -> Result<Vec<u8>> {
        let out_bytes = self.len.div_ceil(8);
        let mut out = Vec::with_capacity(out_bytes);
        let mut ws = DecodeWorkspace::for_tree(self.tree.tree(), self.block_values());
        self.evaluate_spine_predicate_uninit(
            pred,
            negate,
            &mut ws,
            &mut out.spare_capacity_mut()[..out_bytes],
        )?;
        // SAFETY: `evaluate_spine_predicate_uninit` returned `Ok`, so it wrote all `out_bytes`
        // bytes.
        unsafe { out.set_len(out_bytes) };
        Ok(out)
    }

    /// Writes the packed bitmask of [`Self::evaluate_spine_predicate`] into
    /// `out[..self.len.div_ceil(8)]`, without allocating once `ws` has grown to this tree and
    /// block size.
    ///
    /// # Errors
    /// Returns an error if `out` is shorter than `self.len.div_ceil(8)` bytes or a block's
    /// tree payload is malformed.
    pub fn evaluate_spine_predicate_into(
        &self,
        pred: RankPredicate,
        negate: bool,
        ws: &mut DecodeWorkspace,
        out: &mut [u8],
    ) -> Result<()> {
        let out_bytes = self.len.div_ceil(8);
        pivco_ensure!(
            out.len() >= out_bytes,
            "Predicate output length {} < {out_bytes}",
            out.len()
        );
        // SAFETY: `[u8]` and `[MaybeUninit<u8>]` share a layout, and the callee writes only
        // initialized bytes, so `out` stays initialized.
        let out =
            unsafe { &mut *(core::ptr::from_mut(&mut out[..out_bytes]) as *mut [MaybeUninit<u8>]) };
        self.evaluate_spine_predicate_uninit(pred, negate, ws, out)
    }

    /// Writes the packed bitmask into all of `out`, which must be exactly `self.len.div_ceil(8)`
    /// bytes long. Returns `Ok` only once every byte is written.
    fn evaluate_spine_predicate_uninit(
        &self,
        pred: RankPredicate,
        negate: bool,
        ws: &mut DecodeWorkspace,
        out: &mut [MaybeUninit<u8>],
    ) -> Result<()> {
        let mut bits = PackedBits::new(out);
        let block_values = self.block_values();
        let offset = usize::from(self.offset);
        let total_end = offset + self.len;
        for block_idx in 0..self.num_blocks() {
            let block_abs_start = block_idx * block_values;
            let in_block_start = if block_idx == 0 { offset } else { 0 };
            let in_block_end = (total_end - block_abs_start).min(block_values);
            let block_len = self.block_len(block_idx);
            let block_tree_bytes = self.block_tree_slice(block_idx);
            if in_block_start == 0 && in_block_end == block_len {
                ws.eval_spine_block_into_bits(
                    self.tree.tree(),
                    block_len,
                    pred,
                    negate,
                    block_tree_bytes,
                    &mut bits,
                )?;
            } else {
                let block01 =
                    ws.eval_spine_block(self.tree.tree(), block_len, pred, block_tree_bytes)?;
                bits.push_bytes01(&block01[in_block_start..in_block_end], negate);
            }
        }
        bits.finish()
    }
}

#[cfg(test)]
mod packed_result_tests {
    use crate::{
        BlockReader, DecodeWorkspace, PivcoOptions, RankPredicate, Validity, encode_primitive_slice,
    };
    use alloc::vec;
    use alloc::vec::Vec;
    #[test]
    fn full_integer_spine_blocks_after_partial_prefix_match_rank_oracle() {
        for shift in [10u8, 13] {
            let block_values = 1usize << shift;
            let values: Vec<u64> = (0..3 * block_values + 17)
                .map(|i| {
                    if i % 17 == 0 {
                        2
                    } else {
                        u64::from(i % 5 == 0)
                    }
                })
                .collect();
            for mut opts in [
                PivcoOptions::ph(),
                PivcoOptions::pha(),
                PivcoOptions::op_pha(),
            ] {
                opts.block_shift = shift;
                opts.allow_flat = false;
                let encoded =
                    encode_primitive_slice(&values, false, Validity::AllValid, opts).unwrap();
                let headers: Vec<u8> = encoded
                    .block_headers
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect();
                let raw: Vec<u8> = encoded
                    .raw_bits
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect();
                for offset in [0, 3, block_values - 3] {
                    let len = 2 * block_values + 13;
                    let blocks = (offset + len).div_ceil(block_values);
                    let last_len = if blocks == values.len().div_ceil(block_values) {
                        encoded.last_block_len
                    } else {
                        u16::try_from(block_values).unwrap()
                    };
                    let reader = BlockReader {
                        tree: &encoded.tree,
                        headers_bytes: &headers,
                        tree_payload: &encoded.tree_payload,
                        raw_bits: &raw,
                        tree_base_offset: 0,
                        raw_base_word_offset: 0,
                        block_shift: shift,
                        offset: u16::try_from(offset).unwrap(),
                        len,
                        last_block_len: last_len,
                    };
                    let mut ws = DecodeWorkspace::for_tree(&encoded.tree, block_values);
                    for pred in [
                        RankPredicate::Eq(0),
                        RankPredicate::Eq(1),
                        RankPredicate::Eq(2),
                        RankPredicate::Lt(1),
                        RankPredicate::Lt(2),
                    ] {
                        for negate in [false, true] {
                            let mut expected = vec![0u8; len.div_ceil(8)];
                            for (i, &value) in values[offset..offset + len].iter().enumerate() {
                                let rank =
                                    encoded.tree.sym_to_rank[usize::try_from(value).unwrap()];
                                let hit = match pred {
                                    RankPredicate::Eq(r) => rank == r,
                                    RankPredicate::Lt(r) => rank < r,
                                };
                                if hit ^ negate {
                                    expected[i / 8] |= 1 << (i % 8);
                                }
                            }
                            let mut actual = vec![0xa7u8; expected.len() + 2];
                            reader
                                .evaluate_spine_predicate_into(pred, negate, &mut ws, &mut actual)
                                .unwrap();
                            assert_eq!(&actual[..expected.len()], expected);
                            assert_eq!(&actual[expected.len()..], &[0xa7, 0xa7]);
                        }
                    }
                }
            }
        }
    }
}
