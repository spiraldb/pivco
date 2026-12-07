// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

//! Integer encoder: bins values into `Pow2-Bin` symbols and raw bits, then codes each block's
//! symbols with the shared subtree encoder.

#![expect(clippy::cast_possible_truncation)]

use alloc::vec;
use alloc::vec::Vec;

use num_traits::AsPrimitive;

use super::DEFAULT_BLOCK_SHIFT;
use super::IntTree;
use super::MIN_BLOCK_SHIFT;
use super::PivcoBlockOffset;
use super::PivcoOptions;
use super::build_tree;
use super::build_tree_with_options;
use super::pow2_bin::MAX_SYMS;
use super::pow2_bin::encode_pow2_bin;
use super::pow2_bin::pow2_sym_and_ebits;
use crate::codec::MAX_BLOCK_SHIFT;
use crate::codec::MAX_BM_BYTES;
use crate::codec::MAX_STACK_DEPTH;
use crate::codec::encode_block_ranks;
use crate::error::Result;
use crate::error::pivco_bail;
use crate::error::pivco_ensure;
use crate::error::pivco_err;
use crate::format::FormatFeatures;
use crate::simd::PARTITION_SLACK;
use crate::tree::MAX_SYMBOLS;
use crate::tree::PivcoTree;

struct BitWriter {
    words: Vec<u64>,
    acc: u128,
    bits: u32,
}

impl BitWriter {
    fn with_capacity(cap_words: usize) -> Self {
        Self {
            words: Vec::with_capacity(cap_words),
            acc: 0,
            bits: 0,
        }
    }

    /// Branchlessly encodes `slice` into `ranks_out` and appends packed extra bits to `self.words`
    /// in one pass, with a 4-wide fast path for quads where all values are `< 32` (`ebits == 0`).
    #[inline]
    fn write_block_all_valid_unchecked<T>(
        &mut self,
        slice: &[T],
        is_signed: bool,
        sym_to_rank: &[u8; MAX_SYMBOLS],
        ranks_out: &mut [u8],
    ) where
        T: Copy + AsPrimitive<i64> + AsPrimitive<u64>,
    {
        debug_assert_eq!(self.bits, 0);
        let n = slice.len();
        self.words.reserve(n + 1);
        let base_len = self.words.len();
        let spare = self.words.spare_capacity_mut();
        let mut word_idx = 0usize;
        let mut acc = 0u128;
        let mut bits = 0u32;

        let (src_quads, src_tail) = slice.as_chunks::<4>();
        let (dst_quads, dst_tail) = ranks_out[..n].as_chunks_mut::<4>();
        for (dst, q) in dst_quads.iter_mut().zip(src_quads) {
            let u0 = if is_signed {
                AsPrimitive::<i64>::as_(q[0]) as u64
            } else {
                AsPrimitive::<u64>::as_(q[0])
            };
            let u1 = if is_signed {
                AsPrimitive::<i64>::as_(q[1]) as u64
            } else {
                AsPrimitive::<u64>::as_(q[1])
            };
            let u2 = if is_signed {
                AsPrimitive::<i64>::as_(q[2]) as u64
            } else {
                AsPrimitive::<u64>::as_(q[2])
            };
            let u3 = if is_signed {
                AsPrimitive::<i64>::as_(q[3]) as u64
            } else {
                AsPrimitive::<u64>::as_(q[3])
            };
            if (u0 | u1 | u2 | u3) < 32 {
                dst[0] = sym_to_rank[u0 as usize];
                dst[1] = sym_to_rank[u1 as usize];
                dst[2] = sym_to_rank[u2 as usize];
                dst[3] = sym_to_rank[u3 as usize];
                continue;
            }
            for (d, u) in dst.iter_mut().zip([u0, u1, u2, u3]) {
                let (sym, ebits, raw) = encode_pow2_bin(u);
                *d = sym_to_rank[usize::from(sym)];
                acc |= u128::from(raw) << bits;
                bits += u32::from(ebits);
                let full = (bits >> 6) as usize;
                spare[word_idx].write((acc as u64).to_le());
                word_idx += full;
                acc >>= full << 6;
                bits &= 63;
            }
        }
        for (dst, &v) in dst_tail.iter_mut().zip(src_tail) {
            let u = if is_signed {
                AsPrimitive::<i64>::as_(v) as u64
            } else {
                AsPrimitive::<u64>::as_(v)
            };
            let (sym, ebits, raw) = encode_pow2_bin(u);
            *dst = sym_to_rank[usize::from(sym)];
            acc |= u128::from(raw) << bits;
            bits += u32::from(ebits);
            let full = (bits >> 6) as usize;
            spare[word_idx].write((acc as u64).to_le());
            word_idx += full;
            acc >>= full << 6;
            bits &= 63;
        }
        if bits > 0 {
            spare[word_idx].write((acc as u64).to_le());
            word_idx += 1;
        }
        // SAFETY: Every slot in `spare[..word_idx]` was written before `word_idx` advanced past it,
        // and `word_idx <= n < n + 1 <= spare.len()` because each element contributes at most 62 bits.
        unsafe {
            self.words.set_len(base_len + word_idx);
        }
    }

    /// Branchless checked variant of `write_block_all_valid_unchecked`: accumulates negative sign
    /// bits and `max_rank` across the block and validates once at the end.
    #[inline]
    fn write_block_all_valid_checked<T>(
        &mut self,
        slice: &[T],
        is_signed: bool,
        sym_to_rank: &[u8; MAX_SYMBOLS],
        ranks_out: &mut [u8],
    ) -> Result<bool>
    where
        T: Copy + AsPrimitive<i64> + AsPrimitive<u64>,
    {
        debug_assert_eq!(self.bits, 0);
        let n = slice.len();
        self.words.reserve(n + 1);
        let base_len = self.words.len();
        let spare = self.words.spare_capacity_mut();
        let mut word_idx = 0usize;
        let mut acc = 0u128;
        let mut bits = 0u32;
        let mut max_rank = 0u8;
        let mut neg_or = 0i64;

        let (src_quads, src_tail) = slice.as_chunks::<4>();
        let (dst_quads, dst_tail) = ranks_out[..n].as_chunks_mut::<4>();
        for (dst, q) in dst_quads.iter_mut().zip(src_quads) {
            let (u0, u1, u2, u3) = if is_signed {
                let s0: i64 = q[0].as_();
                let s1: i64 = q[1].as_();
                let s2: i64 = q[2].as_();
                let s3: i64 = q[3].as_();
                neg_or |= s0 | s1 | s2 | s3;
                (s0 as u64, s1 as u64, s2 as u64, s3 as u64)
            } else {
                (q[0].as_(), q[1].as_(), q[2].as_(), q[3].as_())
            };
            if (u0 | u1 | u2 | u3) < 32 {
                let r0 = sym_to_rank[u0 as usize];
                let r1 = sym_to_rank[u1 as usize];
                let r2 = sym_to_rank[u2 as usize];
                let r3 = sym_to_rank[u3 as usize];
                max_rank = max_rank.max(r0).max(r1).max(r2).max(r3);
                dst[0] = r0;
                dst[1] = r1;
                dst[2] = r2;
                dst[3] = r3;
                continue;
            }
            for (d, u) in dst.iter_mut().zip([u0, u1, u2, u3]) {
                let (sym, ebits, raw) = encode_pow2_bin(u);
                let rank = sym_to_rank[usize::from(sym)];
                max_rank = max_rank.max(rank);
                *d = rank;
                acc |= u128::from(raw) << bits;
                bits += u32::from(ebits);
                let full = (bits >> 6) as usize;
                spare[word_idx].write((acc as u64).to_le());
                word_idx += full;
                acc >>= full << 6;
                bits &= 63;
            }
        }
        for (dst, &v) in dst_tail.iter_mut().zip(src_tail) {
            let u = if is_signed {
                let s: i64 = v.as_();
                neg_or |= s;
                s as u64
            } else {
                v.as_()
            };
            let (sym, ebits, raw) = encode_pow2_bin(u);
            let rank = sym_to_rank[usize::from(sym)];
            max_rank = max_rank.max(rank);
            *dst = rank;
            acc |= u128::from(raw) << bits;
            bits += u32::from(ebits);
            let full = (bits >> 6) as usize;
            spare[word_idx].write((acc as u64).to_le());
            word_idx += full;
            acc >>= full << 6;
            bits &= 63;
        }
        if is_signed && neg_or < 0 {
            let bad = slice
                .iter()
                .map(|&v| AsPrimitive::<i64>::as_(v))
                .find(|&s| s < 0)
                .unwrap_or(-1);
            return Err(pivco_err!(
                "Pivco requires non-negative values; found {bad}"
            ));
        }
        if max_rank == 0xFF {
            return Ok(false);
        }
        if bits > 0 {
            spare[word_idx].write((acc as u64).to_le());
            word_idx += 1;
        }
        // SAFETY: Every slot in `spare[..word_idx]` was written before `word_idx` advanced past it,
        // and `word_idx <= n < n + 1 <= spare.len()` because each element contributes at most 62 bits.
        unsafe {
            self.words.set_len(base_len + word_idx);
        }
        Ok(true)
    }

    #[inline]
    fn write(&mut self, val: u64, nbits: u8) {
        self.acc |= u128::from(val) << self.bits;
        self.bits += u32::from(nbits);
        if self.bits >= 64 {
            self.words.push((self.acc as u64).to_le());
            self.acc >>= 64;
            self.bits -= 64;
        }
    }

    #[inline]
    fn finish_word_aligned(&mut self) {
        if self.bits > 0 {
            self.words.push((self.acc as u64).to_le());
            self.acc = 0;
            self.bits = 0;
        }
    }
}

/// Validity bitmask for encoding nullable integer slices.
#[derive(Clone, Copy, Debug)]
pub enum Validity<'a> {
    /// Every element is valid.
    AllValid,
    /// Every element is null (no values are read).
    AllInvalid,
    /// LSB-first packed validity bitmap with a starting bit offset.
    Bitmask {
        /// Packed LSB-first validity bytes.
        bytes: &'a [u8],
        /// Starting bit offset within `bytes`.
        bit_offset: usize,
    },
}

/// Invokes `f(run_start, run_end)` for each maximal contiguous run of set bits in
/// `[bit_offset .. bit_offset + len)` of LSB-first packed `bytes`, with indices relative to `0..len`.
fn for_each_set_run<F, E>(
    bytes: &[u8],
    bit_offset: usize,
    len: usize,
    mut f: F,
) -> core::result::Result<(), E>
where
    F: FnMut(usize, usize) -> core::result::Result<(), E>,
{
    let mut i = 0usize;
    while i < len {
        // Skip unset bits.
        while i < len {
            let abs = bit_offset + i;
            let byte = bytes[abs >> 3];
            let bit_in_byte = abs & 7;
            if bit_in_byte == 0 && byte == 0 {
                i = (i + 8).min(len);
                continue;
            }
            let shifted = byte >> bit_in_byte;
            if shifted == 0 {
                i = (i + (8 - bit_in_byte)).min(len);
                continue;
            }
            i += shifted.trailing_zeros() as usize;
            break;
        }
        if i >= len {
            break;
        }
        let start = i;
        // Advance through set bits.
        while i < len {
            let abs = bit_offset + i;
            let byte = bytes[abs >> 3];
            let bit_in_byte = abs & 7;
            if bit_in_byte == 0 && byte == 0xFF {
                i = (i + 8).min(len);
                continue;
            }
            let shifted = (!byte) >> bit_in_byte;
            if shifted == 0 {
                i = (i + (8 - bit_in_byte)).min(len);
                continue;
            }
            i = (i + shifted.trailing_zeros() as usize).min(len);
            break;
        }
        f(start, i)?;
    }
    Ok(())
}

/// Output of encoding a slice of non-negative primitive integers with PIVCO.
pub struct EncodedPivcoBuffers {
    /// Selected `log2(block_values)` in `10..=13`.
    pub block_shift: u8,
    /// Encoded element count of the final block (`1..=block_values`, or `0` when empty).
    pub last_block_len: u16,
    /// Compiled chunk-level wavelet tree.
    pub tree: IntTree,
    /// Optional wire-format features the buffers depend on. Persist these next to the tree and
    /// validate them with [`FormatFeatures::from_bits_for_int`] before reading the buffers back.
    pub features: FormatFeatures,
    /// 4-byte-aligned sentinel offset table (`(num_blocks + 1) * (1 or 2)` `u32` words, little-endian; empty when `len == 0`).
    pub block_headers: Vec<u32>,
    /// Each block's wavelet-tree payload in the split block layout (`FORMAT.md`), 4-byte padded and
    /// concatenated.
    pub tree_payload: Vec<u8>,
    /// 8-byte-aligned contiguous little-endian `u64` words of verbatim extra bits (empty when `!has_extra_bits`).
    pub raw_bits: Vec<u64>,
}

/// Encodes non-negative `values` (`T` integer slice) with `validity` into PIVCO buffers.
pub fn encode_primitive_slice<T>(
    values: &[T],
    is_signed: bool,
    validity: Validity<'_>,
    opts: PivcoOptions,
) -> Result<EncodedPivcoBuffers>
where
    T: Copy + AsPrimitive<i64> + AsPrimitive<u64>,
{
    let block_shift = if opts.block_shift == 0 {
        DEFAULT_BLOCK_SHIFT
    } else {
        opts.block_shift
    };
    pivco_ensure!(
        (MIN_BLOCK_SHIFT..=MAX_BLOCK_SHIFT).contains(&block_shift),
        "Pivco block_shift {block_shift} must be in {MIN_BLOCK_SHIFT}..={MAX_BLOCK_SHIFT}"
    );
    let block_values = 1usize << block_shift;

    let len = values.len();
    if len == 0 {
        let counts = [0u64; MAX_SYMS];
        let tree = IntTree::new(build_tree(&counts, opts.tree_mode, opts.allow_flat));
        return Ok(EncodedPivcoBuffers {
            block_shift,
            last_block_len: 0,
            tree,
            features: FormatFeatures::NONE,
            block_headers: Vec::new(),
            tree_payload: Vec::new(),
            raw_bits: Vec::new(),
        });
    }

    let (counts, fill_sym) = count_chunk_symbols(values, is_signed, validity)?;
    let tree = IntTree::new(build_tree_with_options(&counts, opts));
    let has_extra_bits = tree.has_extra_bits();

    let num_blocks = len.div_ceil(block_values);
    let rem = len & (block_values - 1);
    let last_block_len = if rem == 0 {
        block_values as u16
    } else {
        rem as u16
    };
    let words_per_header = if has_extra_bits { 2 } else { 1 };
    let mut headers_buf = Vec::with_capacity((num_blocks + 1) * words_per_header);
    let lens = tree.tree().code_lens();
    let coded_tree_bits: u64 = counts
        .iter()
        .zip(lens)
        .map(|(&c, l)| c * u64::from(l))
        .sum();
    let est_tree_bytes = (coded_tree_bits.div_ceil(8) as usize) + num_blocks * 16;
    let est_raw_words = if has_extra_bits {
        let raw_bits_sum: u64 = counts[32..]
            .iter()
            .enumerate()
            .map(|(i, &c)| c * u64::from(4 + (i as u8 >> 1)))
            .sum();
        (raw_bits_sum.div_ceil(64) as usize) + num_blocks
    } else {
        0
    };
    let mut tree_payload_buf = Vec::with_capacity(est_tree_bytes);
    let mut raw_bits_words = Vec::with_capacity(est_raw_words);

    let mut scratch = EncodeScratch::new(block_values);
    let fill_rank = tree.sym_to_rank[usize::from(fill_sym)];
    let mut raw_word_cursor = 0usize;

    for block_idx in 0..num_blocks {
        let block_start = block_idx * block_values;
        let block_end = (block_start + block_values).min(len);
        scratch.encode_one_block(
            values,
            block_start,
            block_end,
            is_signed,
            has_extra_bits,
            fill_rank,
            validity,
            &tree,
            opts.pha_enabled,
            &mut raw_word_cursor,
            &mut headers_buf,
            &mut tree_payload_buf,
            &mut raw_bits_words,
        )?;
    }

    // Write final sentinel entry `hdr[num_blocks]`.
    let end_tree_offset = u32::try_from(tree_payload_buf.len())
        .map_err(|_| pivco_err!("Pivco tree_payload exceeds 4 GiB u32 offset limit"))?;
    let end_raw_word_offset = if has_extra_bits {
        u32::try_from(raw_word_cursor)
            .map_err(|_| pivco_err!("Pivco raw_bits exceeds 32 GiB u32 word-offset limit"))?
    } else {
        0u32
    };
    PivcoBlockOffset {
        tree_byte_offset: end_tree_offset,
        raw_word_offset: end_raw_word_offset,
    }
    .write_into(has_extra_bits, &mut headers_buf);

    Ok(EncodedPivcoBuffers {
        block_shift,
        last_block_len,
        tree,
        features: FormatFeatures::NONE,
        block_headers: headers_buf,
        tree_payload: tree_payload_buf,
        raw_bits: raw_bits_words,
    })
}

/// Encodes non-negative `values` using a cached `&mut Option<IntTree>`, skipping the full-chunk
/// symbol histogram and tree build on steady-state chunks. If any value maps to a `Pow2-Bin`
/// symbol absent from the cached tree (or requires extra bits when the cached tree has none),
/// expands the cached tree in place and re-encodes.
///
/// Returns `(buffers, reused)` where `reused == true` iff the existing cached tree was used.
pub fn encode_primitive_slice_with_cached_tree<T>(
    values: &[T],
    is_signed: bool,
    validity: Validity<'_>,
    cached: &mut Option<IntTree>,
    opts: PivcoOptions,
) -> Result<(EncodedPivcoBuffers, bool)>
where
    T: Copy + AsPrimitive<i64> + AsPrimitive<u64>,
{
    let block_shift = if opts.block_shift == 0 {
        DEFAULT_BLOCK_SHIFT
    } else {
        opts.block_shift
    };
    pivco_ensure!(
        (MIN_BLOCK_SHIFT..=MAX_BLOCK_SHIFT).contains(&block_shift),
        "Pivco block_shift {block_shift} must be in {MIN_BLOCK_SHIFT}..={MAX_BLOCK_SHIFT}"
    );
    let len = values.len();
    if len == 0 {
        let bufs = encode_primitive_slice(values, is_signed, validity, opts)?;
        return Ok((bufs, false));
    }

    if let Some(tree) = cached.as_ref()
        && let Some(bufs) =
            try_encode_primitive_with_tree(values, is_signed, validity, tree, opts, block_shift)?
    {
        return Ok((bufs, true));
    }

    let (mut counts, fill_sym) = count_chunk_symbols(values, is_signed, validity)?;
    if let Some(prev) = cached.as_ref() {
        let prev_lens = prev.tree().code_lens();
        for (sym, &l) in prev_lens[..MAX_SYMS].iter().enumerate() {
            if l != 0 && counts[sym] == 0 {
                counts[sym] = 1;
            }
        }
    }
    let new_tree = IntTree::new(build_tree_with_options(&counts, opts));
    let bufs = encode_with_known_tree(
        values,
        is_signed,
        validity,
        &new_tree,
        fill_sym,
        opts,
        block_shift,
    )?;
    *cached = Some(new_tree);
    Ok((bufs, false))
}

fn try_encode_primitive_with_tree<T>(
    values: &[T],
    is_signed: bool,
    validity: Validity<'_>,
    tree: &IntTree,
    opts: PivcoOptions,
    block_shift: u8,
) -> Result<Option<EncodedPivcoBuffers>>
where
    T: Copy + AsPrimitive<i64> + AsPrimitive<u64>,
{
    let block_values = 1usize << block_shift;
    let len = values.len();
    // Reject cached trees that contain symbols outside `0..MAX_SYMS` (which cannot roundtrip
    // through `IntTree::from_bytes`) or that do not satisfy requested `OrderPreserving` mode.
    if tree
        .tree()
        .rank_to_sym()
        .iter()
        .any(|&s| usize::from(s) >= MAX_SYMS)
    {
        return Ok(None);
    }
    if opts.tree_mode == crate::tree::PivcoTreeMode::OrderPreserving
        && !tree.tree().is_order_preserving()
    {
        return Ok(None);
    }
    if !opts.allow_flat
        && tree
            .tree()
            .nodes
            .iter()
            .any(|n| matches!(n, crate::tree::PivcoNode::Flat { .. }))
    {
        return Ok(None);
    }
    let has_extra_bits = tree.has_extra_bits();
    let fill_sym = (0..32usize)
        .find(|&s| tree.sym_to_rank[s] != 0xFF)
        .unwrap_or(0);
    let fill_rank = if tree.sym_to_rank[fill_sym] == 0xFF {
        // Only check whether any nulls exist when the cached tree lacks an exact `< 32` symbol.
        let has_nulls = match validity {
            Validity::AllValid => false,
            Validity::AllInvalid => len > 0,
            Validity::Bitmask { bytes, bit_offset } => {
                let mut valid = 0usize;
                let _ = for_each_set_run::<_, core::convert::Infallible>(
                    bytes,
                    bit_offset,
                    len,
                    |rs, re| {
                        valid += re - rs;
                        Ok(())
                    },
                );
                valid < len
            }
        };
        if has_nulls {
            return Ok(None);
        }
        0
    } else {
        tree.sym_to_rank[fill_sym]
    };

    let num_blocks = len.div_ceil(block_values);
    let rem = len & (block_values - 1);
    let last_block_len = if rem == 0 {
        block_values as u16
    } else {
        rem as u16
    };
    let words_per_header = if has_extra_bits { 2 } else { 1 };
    let mut headers_buf = Vec::with_capacity((num_blocks + 1) * words_per_header);
    let mut tree_payload_buf = Vec::with_capacity(len);
    let mut bit_writer = if has_extra_bits {
        BitWriter::with_capacity(len / 2 + num_blocks)
    } else {
        BitWriter::with_capacity(0)
    };
    let mut scratch = EncodeScratch::new(block_values);

    for block_idx in 0..num_blocks {
        let block_start = block_idx * block_values;
        let block_end = (block_start + block_values).min(len);
        let slice = &values[block_start..block_end];
        let block_len = slice.len();
        let tree_byte_offset = u32::try_from(tree_payload_buf.len())
            .map_err(|_| pivco_err!("Pivco tree_payload exceeds 4 GiB u32 offset limit"))?;
        let raw_word_offset = if has_extra_bits {
            u32::try_from(bit_writer.words.len())
                .map_err(|_| pivco_err!("Pivco raw_bits exceeds 32 GiB u32 word-offset limit"))?
        } else {
            0u32
        };
        PivcoBlockOffset {
            tree_byte_offset,
            raw_word_offset,
        }
        .write_into(has_extra_bits, &mut headers_buf);

        let ok = populate_block_ranks_checked(
            slice,
            block_start,
            is_signed,
            has_extra_bits,
            fill_rank,
            validity,
            &tree.sym_to_rank,
            &mut scratch.ranks_root[..block_len],
            &mut bit_writer,
        )?;
        if !ok {
            return Ok(None);
        }
        if has_extra_bits {
            bit_writer.finish_word_aligned();
        }
        encode_block_ranks(
            tree.tree(),
            &scratch.ranks_root[..block_len],
            opts.pha_enabled,
            &mut scratch.bm_scratch,
            &mut scratch.part_arena,
            &mut scratch.rans_words,
            &mut scratch.hdr_buf,
            &mut scratch.body_buf,
            &mut tree_payload_buf,
        )?;
    }

    let end_tree_offset = u32::try_from(tree_payload_buf.len())
        .map_err(|_| pivco_err!("Pivco tree_payload exceeds 4 GiB u32 offset limit"))?;
    let end_raw_word_offset = if has_extra_bits {
        u32::try_from(bit_writer.words.len())
            .map_err(|_| pivco_err!("Pivco raw_bits exceeds 32 GiB u32 word-offset limit"))?
    } else {
        0u32
    };
    PivcoBlockOffset {
        tree_byte_offset: end_tree_offset,
        raw_word_offset: end_raw_word_offset,
    }
    .write_into(has_extra_bits, &mut headers_buf);

    Ok(Some(EncodedPivcoBuffers {
        block_shift,
        last_block_len,
        tree: tree.clone(),
        features: FormatFeatures::NONE,
        block_headers: headers_buf,
        tree_payload: tree_payload_buf,
        raw_bits: bit_writer.words,
    }))
}

fn encode_with_known_tree<T>(
    values: &[T],
    is_signed: bool,
    validity: Validity<'_>,
    tree: &IntTree,
    fill_sym: u8,
    opts: PivcoOptions,
    block_shift: u8,
) -> Result<EncodedPivcoBuffers>
where
    T: Copy + AsPrimitive<i64> + AsPrimitive<u64>,
{
    let block_values = 1usize << block_shift;
    let len = values.len();
    let has_extra_bits = tree.has_extra_bits();
    let num_blocks = len.div_ceil(block_values);
    let rem = len & (block_values - 1);
    let last_block_len = if rem == 0 {
        block_values as u16
    } else {
        rem as u16
    };
    let words_per_header = if has_extra_bits { 2 } else { 1 };
    let mut headers_buf = Vec::with_capacity((num_blocks + 1) * words_per_header);
    let mut tree_payload_buf = Vec::with_capacity(len);
    let mut raw_bits_words = if has_extra_bits {
        Vec::with_capacity(len / 2 + num_blocks)
    } else {
        Vec::new()
    };
    let mut scratch = EncodeScratch::new(block_values);
    let fill_rank = tree.sym_to_rank[usize::from(fill_sym)];
    let mut raw_word_cursor = 0usize;
    for block_idx in 0..num_blocks {
        let block_start = block_idx * block_values;
        let block_end = (block_start + block_values).min(len);
        scratch.encode_one_block(
            values,
            block_start,
            block_end,
            is_signed,
            has_extra_bits,
            fill_rank,
            validity,
            tree,
            opts.pha_enabled,
            &mut raw_word_cursor,
            &mut headers_buf,
            &mut tree_payload_buf,
            &mut raw_bits_words,
        )?;
    }
    let end_tree_offset = u32::try_from(tree_payload_buf.len())
        .map_err(|_| pivco_err!("Pivco tree_payload exceeds 4 GiB u32 offset limit"))?;
    let end_raw_word_offset = if has_extra_bits {
        u32::try_from(raw_word_cursor)
            .map_err(|_| pivco_err!("Pivco raw_bits exceeds 32 GiB u32 word-offset limit"))?
    } else {
        0u32
    };
    PivcoBlockOffset {
        tree_byte_offset: end_tree_offset,
        raw_word_offset: end_raw_word_offset,
    }
    .write_into(has_extra_bits, &mut headers_buf);

    Ok(EncodedPivcoBuffers {
        block_shift,
        last_block_len,
        tree: tree.clone(),
        features: FormatFeatures::NONE,
        block_headers: headers_buf,
        tree_payload: tree_payload_buf,
        raw_bits: raw_bits_words,
    })
}

/// Checked variant of [`populate_block_ranks`] that rejects negative signed values (via `Err`)
/// and returns `Ok(false)` if any valid value maps to a symbol absent from `sym_to_rank`.
#[expect(clippy::too_many_arguments)]
fn populate_block_ranks_checked<T>(
    slice: &[T],
    block_start: usize,
    is_signed: bool,
    has_extra_bits: bool,
    fill_rank: u8,
    validity: Validity<'_>,
    sym_to_rank: &[u8; MAX_SYMBOLS],
    ranks_out: &mut [u8],
    bit_writer: &mut BitWriter,
) -> Result<bool>
where
    T: Copy + AsPrimitive<i64> + AsPrimitive<u64>,
{
    match validity {
        Validity::AllValid => {
            if has_extra_bits {
                return bit_writer.write_block_all_valid_checked(
                    slice,
                    is_signed,
                    sym_to_rank,
                    ranks_out,
                );
            }
            let mut max_rank = 0u8;
            let mut overflow_or = 0u64;
            let mut neg_or = 0i64;
            for (dst, &v) in ranks_out.iter_mut().zip(slice) {
                let u = if is_signed {
                    let s: i64 = v.as_();
                    neg_or |= s;
                    s as u64
                } else {
                    v.as_()
                };
                overflow_or |= u;
                let rank = sym_to_rank[(u as usize) & 31];
                max_rank = max_rank.max(rank);
                *dst = rank;
            }
            if is_signed && neg_or < 0 {
                let bad = slice
                    .iter()
                    .map(|&v| AsPrimitive::<i64>::as_(v))
                    .find(|&s| s < 0)
                    .unwrap_or(-1);
                return Err(pivco_err!(
                    "Pivco requires non-negative values; found {bad}"
                ));
            }
            if overflow_or >= 32 || max_rank == 0xFF {
                return Ok(false);
            }
        }
        Validity::Bitmask { bytes, bit_offset } => {
            ranks_out.fill(fill_rank);
            let mut missing = false;
            for_each_set_run(bytes, bit_offset + block_start, slice.len(), |rs, re| {
                for (dst, &v) in ranks_out[rs..re].iter_mut().zip(&slice[rs..re]) {
                    let u = if is_signed {
                        let s: i64 = v.as_();
                        pivco_ensure!(s >= 0, "Pivco requires non-negative values; found {s}");
                        s as u64
                    } else {
                        v.as_()
                    };
                    if !has_extra_bits && u >= 32 {
                        missing = true;
                        return Ok(());
                    }
                    let (sym, ebits, raw) = encode_pow2_bin(u);
                    let rank = sym_to_rank[usize::from(sym)];
                    if rank == 0xFF {
                        missing = true;
                        return Ok(());
                    }
                    *dst = rank;
                    if has_extra_bits && ebits > 0 {
                        bit_writer.write(raw, ebits);
                    }
                }
                Ok(())
            })?;
            if missing {
                return Ok(false);
            }
            if has_extra_bits {
                bit_writer.finish_word_aligned();
            }
        }
        Validity::AllInvalid => {
            ranks_out.fill(fill_rank);
            if has_extra_bits {
                bit_writer.finish_word_aligned();
            }
        }
    }
    Ok(true)
}

fn count_chunk_symbols<T>(
    values: &[T],
    is_signed: bool,
    validity: Validity<'_>,
) -> Result<([u64; MAX_SYMS], u8)>
where
    T: Copy + AsPrimitive<i64> + AsPrimitive<u64>,
{
    let len = values.len();
    let mut counts = [0u64; MAX_SYMS];
    let mut valid_count = 0u64;

    match validity {
        Validity::AllValid => {
            if is_signed {
                for seg in values.chunks(1 << 28) {
                    let mut s0 = [0u32; MAX_SYMS];
                    let mut s1 = [0u32; MAX_SYMS];
                    let mut s2 = [0u32; MAX_SYMS];
                    let mut s3 = [0u32; MAX_SYMS];
                    let (quads, tail) = seg.as_chunks::<4>();
                    for q in quads {
                        let a = AsPrimitive::<i64>::as_(q[0]);
                        let b = AsPrimitive::<i64>::as_(q[1]);
                        let c = AsPrimitive::<i64>::as_(q[2]);
                        let d = AsPrimitive::<i64>::as_(q[3]);
                        pivco_ensure!(
                            (a | b | c | d) >= 0,
                            "Pivco::encode requires non-negative integer values; wrap negative arrays with ZigZag"
                        );
                        s0[pow2_sym_and_ebits(a as u64).0] += 1;
                        s1[pow2_sym_and_ebits(b as u64).0] += 1;
                        s2[pow2_sym_and_ebits(c as u64).0] += 1;
                        s3[pow2_sym_and_ebits(d as u64).0] += 1;
                    }
                    for &v in tail {
                        let signed = AsPrimitive::<i64>::as_(v);
                        pivco_ensure!(
                            signed >= 0,
                            "Pivco::encode requires non-negative integer values (got {signed}); wrap negative arrays with ZigZag"
                        );
                        s0[pow2_sym_and_ebits(signed as u64).0] += 1;
                    }
                    for i in 0..MAX_SYMS {
                        counts[i] += u64::from(s0[i])
                            + u64::from(s1[i])
                            + u64::from(s2[i])
                            + u64::from(s3[i]);
                    }
                }
            } else {
                for seg in values.chunks(1 << 28) {
                    let mut s0 = [0u32; MAX_SYMS];
                    let mut s1 = [0u32; MAX_SYMS];
                    let mut s2 = [0u32; MAX_SYMS];
                    let mut s3 = [0u32; MAX_SYMS];
                    let (quads, tail) = seg.as_chunks::<4>();
                    for q in quads {
                        let u0 = AsPrimitive::<u64>::as_(q[0]);
                        let u1 = AsPrimitive::<u64>::as_(q[1]);
                        let u2 = AsPrimitive::<u64>::as_(q[2]);
                        let u3 = AsPrimitive::<u64>::as_(q[3]);
                        if (u0 | u1 | u2 | u3) < 32 {
                            s0[u0 as usize] += 1;
                            s1[u1 as usize] += 1;
                            s2[u2 as usize] += 1;
                            s3[u3 as usize] += 1;
                        } else {
                            s0[pow2_sym_and_ebits(u0).0] += 1;
                            s1[pow2_sym_and_ebits(u1).0] += 1;
                            s2[pow2_sym_and_ebits(u2).0] += 1;
                            s3[pow2_sym_and_ebits(u3).0] += 1;
                        }
                    }
                    for &v in tail {
                        s0[pow2_sym_and_ebits(AsPrimitive::<u64>::as_(v)).0] += 1;
                    }
                    for i in 0..MAX_SYMS {
                        counts[i] += u64::from(s0[i])
                            + u64::from(s1[i])
                            + u64::from(s2[i])
                            + u64::from(s3[i]);
                    }
                }
            }
            valid_count = len as u64;
        }
        Validity::AllInvalid => {}
        Validity::Bitmask { bytes, bit_offset } => {
            for_each_set_run(bytes, bit_offset, len, |start, end| {
                if is_signed {
                    for &v in &values[start..end] {
                        let signed = AsPrimitive::<i64>::as_(v);
                        if signed < 0 {
                            pivco_bail!(
                                "Pivco::encode requires non-negative integer values (got {signed}); wrap negative arrays with ZigZag"
                            );
                        }
                        counts[pow2_sym_and_ebits(signed as u64).0] += 1;
                    }
                } else {
                    for &v in &values[start..end] {
                        counts[pow2_sym_and_ebits(AsPrimitive::<u64>::as_(v)).0] += 1;
                    }
                }
                valid_count += (end - start) as u64;
                Ok(())
            })?;
        }
    }

    let mut fill_sym = 0u8;
    let mut best_exact_count = 0u64;
    for (sym, &cnt) in counts[..32].iter().enumerate() {
        if cnt > best_exact_count {
            best_exact_count = cnt;
            fill_sym = sym as u8;
        }
    }

    let fill_positions = (len as u64).saturating_sub(valid_count);
    counts[usize::from(fill_sym)] += fill_positions;
    Ok((counts, fill_sym))
}

struct EncodeScratch {
    ranks_root: Vec<u8>,
    part_arena: Vec<Vec<u8>>,
    bm_scratch: [u8; MAX_BM_BYTES],
    rans_words: Vec<u16>,
    hdr_buf: Vec<u8>,
    body_buf: Vec<u8>,
    bit_writer: BitWriter,
}

impl EncodeScratch {
    fn new(block_values: usize) -> Self {
        Self {
            ranks_root: vec![0u8; block_values + PARTITION_SLACK],
            // Each level grows on first use, so one-shot encodes of shallow trees zero nothing.
            part_arena: vec![Vec::new(); MAX_STACK_DEPTH],
            bm_scratch: [0u8; MAX_BM_BYTES],
            rans_words: Vec::with_capacity(block_values / 16),
            hdr_buf: Vec::with_capacity(64),
            body_buf: Vec::with_capacity(block_values),
            bit_writer: BitWriter::with_capacity(0),
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn encode_one_block<T>(
        &mut self,
        values: &[T],
        block_start: usize,
        block_end: usize,
        is_signed: bool,
        has_extra_bits: bool,
        fill_rank: u8,
        validity: Validity<'_>,
        tree: &PivcoTree,
        pha_enabled: bool,
        raw_word_cursor: &mut usize,
        headers_buf: &mut Vec<u32>,
        tree_payload_buf: &mut Vec<u8>,
        raw_bits_words: &mut Vec<u64>,
    ) -> Result<()>
    where
        T: Copy + AsPrimitive<i64> + AsPrimitive<u64>,
    {
        let block_len = block_end - block_start;
        let tree_byte_offset = u32::try_from(tree_payload_buf.len())
            .map_err(|_| pivco_err!("Pivco tree_payload exceeds 4 GiB u32 offset limit"))?;
        let raw_word_offset = if has_extra_bits {
            u32::try_from(*raw_word_cursor)
                .map_err(|_| pivco_err!("Pivco raw_bits exceeds 32 GiB u32 word-offset limit"))?
        } else {
            0u32
        };

        // Raw bits go straight into `raw_bits_words`: lend it to the writer for this block.
        core::mem::swap(&mut self.bit_writer.words, raw_bits_words);
        self.bit_writer.acc = 0;
        self.bit_writer.bits = 0;
        let raw_start = self.bit_writer.words.len();
        populate_block_ranks(
            &values[block_start..block_end],
            block_start,
            is_signed,
            has_extra_bits,
            fill_rank,
            validity,
            &tree.sym_to_rank,
            &mut self.ranks_root[..block_len],
            &mut self.bit_writer,
        );
        let raw_written = self.bit_writer.words.len() - raw_start;
        core::mem::swap(&mut self.bit_writer.words, raw_bits_words);

        debug_assert!(tree_payload_buf.len().is_multiple_of(4));
        encode_block_ranks(
            tree,
            &self.ranks_root[..block_len],
            pha_enabled,
            &mut self.bm_scratch,
            &mut self.part_arena,
            &mut self.rans_words,
            &mut self.hdr_buf,
            &mut self.body_buf,
            tree_payload_buf,
        )?;

        PivcoBlockOffset {
            tree_byte_offset,
            raw_word_offset,
        }
        .write_into(has_extra_bits, headers_buf);

        debug_assert!(tree_payload_buf.len().is_multiple_of(4));

        if has_extra_bits {
            *raw_word_cursor += raw_written;
        }

        Ok(())
    }
}

#[expect(clippy::too_many_arguments)]
fn populate_block_ranks<T>(
    slice: &[T],
    block_start: usize,
    is_signed: bool,
    has_extra_bits: bool,
    fill_rank: u8,
    validity: Validity<'_>,
    sym_to_rank: &[u8; MAX_SYMBOLS],
    ranks_out: &mut [u8],
    bit_writer: &mut BitWriter,
) where
    T: Copy + AsPrimitive<i64> + AsPrimitive<u64>,
{
    match validity {
        Validity::AllValid => {
            if has_extra_bits {
                bit_writer.write_block_all_valid_unchecked(
                    slice,
                    is_signed,
                    sym_to_rank,
                    ranks_out,
                );
            } else {
                for (dst, &v) in ranks_out.iter_mut().zip(slice) {
                    let u = if is_signed {
                        AsPrimitive::<i64>::as_(v) as u64
                    } else {
                        AsPrimitive::<u64>::as_(v)
                    };
                    *dst = sym_to_rank[usize::from(u as u8)];
                }
            }
        }
        Validity::Bitmask { bytes, bit_offset } => {
            // `fill_rank` always corresponds to an exact symbol in `0..32` (`ebits == 0`), so
            // pre-filling `ranks_out` and visiting valid runs in ascending order emits the exact
            // `raw_bits` stream with zero per-element bit lookups.
            ranks_out.fill(fill_rank);
            let _ = for_each_set_run::<_, core::convert::Infallible>(
                bytes,
                bit_offset + block_start,
                slice.len(),
                |run_start, run_end| {
                    for (dst, &v) in ranks_out[run_start..run_end]
                        .iter_mut()
                        .zip(&slice[run_start..run_end])
                    {
                        let u = if is_signed {
                            AsPrimitive::<i64>::as_(v) as u64
                        } else {
                            AsPrimitive::<u64>::as_(v)
                        };
                        let (sym, ebits, raw) = encode_pow2_bin(u);
                        *dst = sym_to_rank[usize::from(sym)];
                        if has_extra_bits && ebits > 0 {
                            bit_writer.write(raw, ebits);
                        }
                    }
                    Ok(())
                },
            );
            if has_extra_bits {
                bit_writer.finish_word_aligned();
            }
        }
        Validity::AllInvalid => {
            ranks_out.fill(fill_rank);
            if has_extra_bits {
                bit_writer.finish_word_aligned();
            }
        }
    }
}
