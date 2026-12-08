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
use super::RAW_WIDTHS;
use super::build_tree;
use super::pow2_bin::MAX_SYMS;
use super::pow2_bin::encode_pow2_bin;
use super::pow2_bin::pow2_sym_and_ebits;
use crate::codec::MAX_BLOCK_SHIFT;
use crate::codec::MAX_BM_BYTES;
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
    lo: u64,
    bits: u32,
}

impl BitWriter {
    fn with_capacity(cap_words: usize) -> Self {
        Self {
            words: Vec::with_capacity(cap_words),
            lo: 0,
            bits: 0,
        }
    }

    /// Encodes a full `Validity::AllValid` block of `Pow2-Bin` ranks + raw bits directly into
    /// `self.words` spare capacity (no per-word `Vec::push`, single `u < 32` check per value).
    ///
    /// When `CHECKED` is `true`, validates non-negative signed values (`Err`) and returns
    /// `Ok(false)` if any symbol is absent from `sym_to_rank` (`0xFF`).
    #[inline]
    fn write_block_all_valid<const CHECKED: bool, T>(
        &mut self,
        slice: &[T],
        is_signed: bool,
        max_raw_bits: u8,
        sym_to_rank: &[u8; MAX_SYMBOLS],
        ranks_out: &mut [u8],
    ) -> Result<bool>
    where
        T: Copy + AsPrimitive<i64> + AsPrimitive<u64>,
    {
        debug_assert_eq!(self.bits, 0);
        let n = slice.len();
        let max_words = if CHECKED {
            n
        } else {
            n.saturating_mul(usize::from(max_raw_bits)).div_ceil(64)
        };
        self.words.reserve(max_words + 1);
        let base_len = self.words.len();
        let spare = self.words.spare_capacity_mut();
        let mut word_idx = 0usize;
        let mut lo = 0u64;
        let mut bits = 0u32;
        let mut max_rank = 0u8;
        let mut neg_or = 0i64;

        for (dst, &v) in ranks_out[..n].iter_mut().zip(slice) {
            let u = if is_signed {
                let s: i64 = v.as_();
                if CHECKED {
                    neg_or |= s;
                }
                s as u64
            } else {
                v.as_()
            };
            if u < 32 {
                let rank = sym_to_rank[u as usize];
                if CHECKED {
                    max_rank = max_rank.max(rank);
                }
                *dst = rank;
            } else {
                let ebits = 62 - (u.leading_zeros() as u8);
                let sym = ((u >> ebits) as u8) + (ebits << 1) + 22;
                let raw = u & ((1u64 << ebits) - 1);
                let rank = sym_to_rank[usize::from(sym)];
                if CHECKED {
                    max_rank = max_rank.max(rank);
                }
                *dst = rank;
                let b = bits;
                lo |= raw << b;
                let new_bits = b + u32::from(ebits);
                if new_bits >= 64 {
                    spare[word_idx].write(lo.to_le());
                    word_idx += 1;
                    lo = raw >> (64 - b);
                    bits = new_bits - 64;
                } else {
                    bits = new_bits;
                }
            }
        }
        if CHECKED {
            if is_signed && neg_or < 0 {
                return Err(negative_value_err(slice));
            }
            if max_rank == 0xFF {
                return Ok(false);
            }
        }
        if bits > 0 {
            spare[word_idx].write(lo.to_le());
            word_idx += 1;
        }
        // SAFETY: Every slot in `spare[..word_idx]` was written before `word_idx` advanced past it,
        // and `word_idx <= max_words < max_words + 1 <= spare.len()` (at most `max_raw_bits` bits
        // per element when unchecked, or 62 bits per element when checked).
        unsafe {
            self.words.set_len(base_len + word_idx);
        }
        Ok(true)
    }

    #[inline]
    fn write(&mut self, val: u64, nbits: u8) {
        // Invariant: `self.bits < 64` and `nbits <= 62` (`val < (1u64 << nbits)`).
        let b = self.bits;
        self.lo |= val << b;
        let new_bits = b + u32::from(nbits);
        if new_bits >= 64 {
            self.words.push(self.lo.to_le());
            // `nbits <= 62` and `new_bits >= 64` imply `2 <= b <= 63`, so `1 <= 64 - b <= 62`.
            self.lo = val >> (64 - b);
            self.bits = new_bits - 64;
        } else {
            self.bits = new_bits;
        }
    }

    #[inline]
    fn finish_word_aligned(&mut self) {
        if self.bits > 0 {
            self.words.push(self.lo.to_le());
            self.lo = 0;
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
    #[cfg(target_arch = "x86_64")]
    if matches!(validity, Validity::AllValid)
        && values.len() >= 32_768
        && (core::any::TypeId::of::<T>() == core::any::TypeId::of::<u32>()
            || (is_signed && core::any::TypeId::of::<T>() == core::any::TypeId::of::<i32>()))
    {
        // SAFETY: Exact u32/i32 TypeId proves size and alignment. The signed i32
        // route validates every negative value in the full scan. u32 remains
        // nonnegative even when the caller requests signed conversion. Unsigned
        // i32 and custom casts retain their original conversion path.
        let narrow =
            unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<u32>(), values.len()) };
        if let Some(modal) = small_u32::sample_mode(narrow) {
            let check_sign =
                is_signed && core::any::TypeId::of::<T>() == core::any::TypeId::of::<i32>();
            return encode_prebinned_modal32(narrow, modal, check_sign, block_shift, opts);
        }
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(validity, Validity::AllValid)
        && values.len() >= 32_768
        && (core::any::TypeId::of::<T>() == core::any::TypeId::of::<u16>()
            || (is_signed && core::any::TypeId::of::<T>() == core::any::TypeId::of::<i16>()))
    {
        // SAFETY: Exact u16/i16 TypeId proves size and alignment. The signed i16
        // route validates every negative value in the full scan. u16 remains
        // nonnegative even when the caller requests signed conversion. Unsigned
        // i16 and custom casts retain their original conversion path.
        let narrow =
            unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<u16>(), values.len()) };
        if let Some(modal) = small_u16::sample_mode(narrow) {
            let check_sign =
                is_signed && core::any::TypeId::of::<T>() == core::any::TypeId::of::<i16>();
            return encode_prebinned_modal16(narrow, modal, check_sign, block_shift, opts);
        }
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(validity, Validity::AllValid)
        && values.len() >= 32_768
        && (core::any::TypeId::of::<T>() == core::any::TypeId::of::<u64>()
            || core::any::TypeId::of::<T>() == core::any::TypeId::of::<i64>())
    {
        // SAFETY: Exact 64-bit primitive TypeId proves representation/alignment.
        // Signed negative exceptions are checked in the complete staged scan.
        let values =
            unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<u64>(), values.len()) };
        if let Some(modal) = small_u64::sample_mode(values) {
            return encode_prebinned_modal(values, modal, is_signed, block_shift, opts);
        }
    }
    if matches!(validity, Validity::AllValid) && values.len() >= 1024 {
        let mut any_wide = false;
        let mut any_small = false;
        for &value in values.iter().take(8) {
            let wide = if is_signed {
                AsPrimitive::<i64>::as_(value) >= 32
            } else {
                AsPrimitive::<u64>::as_(value) >= 32
            };
            any_wide |= wide;
            any_small |= !wide;
        }
        if any_wide {
            return match (is_signed, any_small) {
                (false, false) => encode_prebinned::<T, false, false>(values, block_shift, opts),
                (false, true) => encode_prebinned::<T, false, true>(values, block_shift, opts),
                (true, false) => encode_prebinned::<T, true, false>(values, block_shift, opts),
                (true, true) => encode_prebinned::<T, true, true>(values, block_shift, opts),
            };
        }
    }
    encode_primitive_slice_legacy(values, is_signed, validity, opts)
}

// Original retained function body and arguments; isolate it from new routing.
#[inline(never)]
fn encode_primitive_slice_legacy<T>(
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
        let tree = IntTree::new(build_tree(&counts, opts, block_values));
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

    if !is_signed
        && matches!(validity, Validity::AllValid)
        && len >= 1024
        && values
            .iter()
            .take(8)
            .all(|&x| AsPrimitive::<u64>::as_(x) >= 32)
    {
        return encode_prebinned_unsigned(values, block_shift, opts);
    }
    let (counts, fill_sym) = count_chunk_symbols(values, is_signed, validity)?;
    let tree = IntTree::new(build_tree(&counts, opts, block_values));
    let has_extra_bits = tree.has_extra_bits();
    if matches!(validity, Validity::AllValid)
        && len >= 1024
        && has_extra_bits
        && counts[..32].iter().sum::<u64>() >= (len - len / 8) as u64
        && (core::any::TypeId::of::<T>() == core::any::TypeId::of::<u8>()
            || (is_signed && core::any::TypeId::of::<T>() == core::any::TypeId::of::<i8>()))
    {
        // SAFETY: TypeId matches exactly u8 or i8, both one-byte primitives with
        // alignment one. For signed i8, the complete histogram already validated
        // every value as nonnegative, so its byte representation equals As<i64>.
        // All u8 conversions agree. Custom AsPrimitive types never enter here.
        let bytes = unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), len) };
        return encode_small_byte_blocks(bytes, tree, &counts, block_shift, opts);
    }

    let num_blocks = len.div_ceil(block_values);
    let rem = len & (block_values - 1);
    let last_block_len = if rem == 0 {
        block_values as u16
    } else {
        rem as u16
    };
    #[cfg(target_arch = "x86_64")]
    if matches!(validity, Validity::AllValid)
        && len >= 1024
        && has_extra_bits
        && fill_sym < 32
        && counts[usize::from(fill_sym)] >= (len - len / 8) as u64
        && (core::any::TypeId::of::<T>() == core::any::TypeId::of::<u64>()
            || (is_signed && core::any::TypeId::of::<T>() == core::any::TypeId::of::<i64>()))
        && crate::simd::x86::features().avx2
    {
        // SAFETY: TypeId matches exact u64 or i64, with the same size/alignment.
        // The complete signed histogram has rejected every negative i64 value.
        let values = unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<u64>(), len) };
        return encode_small_u64_blocks(values, tree, &counts, block_shift, fill_sym, opts);
    }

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

// Small-dominant byte primitives: vector rank lookup plus a packed wide-value mask.
// Visit only the mask's set bits when writing extra bits. No chunk-sized symbol cache.
#[inline(never)]
fn encode_small_byte_blocks(
    values: &[u8],
    tree: IntTree,
    counts: &[u64; MAX_SYMS],
    block_shift: u8,
    opts: PivcoOptions,
) -> Result<EncodedPivcoBuffers> {
    let n = values.len();
    let block_values = 1usize << block_shift;
    let num_blocks = n.div_ceil(block_values);
    debug_assert!(n > 0 && tree.has_extra_bits());
    let mut rank_lut = [0u8; 256];
    for (value, rank) in rank_lut.iter_mut().enumerate() {
        *rank = tree.sym_to_rank[usize::from(encode_pow2_bin(value as u64).0)];
    }
    let max_sym = counts
        .iter()
        .rposition(|&count| count != 0)
        .ok_or_else(|| pivco_err!("Pivco nonempty byte input has an empty histogram"))?;
    let max_value = super::pow2_bin::sym_max_value(max_sym as u8) as u8;
    let coded_bits: u64 = counts
        .iter()
        .zip(tree.tree().code_lens())
        .map(|(&c, l)| c * u64::from(l))
        .sum();
    let raw_bits: u64 = counts[32..]
        .iter()
        .enumerate()
        .map(|(i, &c)| c * u64::from(4 + (i as u8 >> 1)))
        .sum();
    let mut tree_payload = Vec::with_capacity(coded_bits.div_ceil(8) as usize + num_blocks * 16);
    let mut block_headers = Vec::with_capacity((num_blocks + 1) * 2);
    let mut writer = BitWriter::with_capacity(raw_bits.div_ceil(64) as usize + num_blocks);
    let mut scratch = EncodeScratch::new(block_values);
    let mut mask_bytes = [core::mem::MaybeUninit::<u8>::uninit(); MAX_BM_BYTES];
    for block in values.chunks(block_values) {
        let tree_start = u32::try_from(tree_payload.len())
            .map_err(|_| pivco_err!("Pivco tree_payload exceeds 4 GiB u32 offset limit"))?;
        let raw_start = u32::try_from(writer.words.len())
            .map_err(|_| pivco_err!("Pivco raw_bits exceeds 32 GiB u32 word-offset limit"))?;
        crate::simd::map_bytes_lut_bounded(
            block,
            &rank_lut,
            max_value,
            &mut scratch.ranks_root[..block.len()],
        );
        let full = block.len() / 64 * 64;
        crate::simd::byte_predicate_words_into::<true>(
            &block[..full],
            32,
            true,
            &mut mask_bytes[..full / 8],
        );
        for (group, packed) in block[..full]
            .as_chunks::<64>()
            .0
            .iter()
            .zip(mask_bytes[..full / 8].as_chunks::<8>().0)
        {
            // SAFETY: The predicate writer initializes exactly full/8 bytes above.
            let bytes = core::array::from_fn(|i| unsafe { packed[i].assume_init() });
            let mut word = u64::from_le_bytes(bytes);
            while word != 0 {
                let i = word.trailing_zeros() as usize;
                let (_, width, raw) = encode_pow2_bin(u64::from(group[i]));
                debug_assert!(width > 0);
                writer.write(raw, width);
                word &= word - 1;
            }
        }
        for &value in &block[full..] {
            if value >= 32 {
                let (_, width, raw) = encode_pow2_bin(u64::from(value));
                writer.write(raw, width);
            }
        }
        writer.finish_word_aligned();
        encode_block_ranks(
            false,
            &tree,
            &mut scratch.ranks_root[..block.len() + PARTITION_SLACK],
            block.len(),
            opts.pha_enabled,
            &mut scratch.bm_scratch,
            &mut scratch.rans_words,
            &mut scratch.part_arena,
            &mut scratch.hdr_buf,
            &mut tree_payload,
        )?;
        PivcoBlockOffset {
            tree_byte_offset: tree_start,
            raw_word_offset: raw_start,
        }
        .write_into(true, &mut block_headers);
    }
    PivcoBlockOffset {
        tree_byte_offset: u32::try_from(tree_payload.len())
            .map_err(|_| pivco_err!("Pivco tree_payload exceeds 4 GiB u32 offset limit"))?,
        raw_word_offset: u32::try_from(writer.words.len())
            .map_err(|_| pivco_err!("Pivco raw_bits exceeds 32 GiB u32 word-offset limit"))?,
    }
    .write_into(true, &mut block_headers);
    Ok(EncodedPivcoBuffers {
        block_shift,
        last_block_len: ((n - 1) % block_values + 1) as u16,
        tree,
        features: FormatFeatures::NONE,
        block_headers,
        tree_payload,
        raw_bits: writer.words,
    })
}

#[cfg(target_arch = "x86_64")]
#[path = "small_u16.rs"]
mod small_u16;
#[cfg(target_arch = "x86_64")]
#[path = "small_u32.rs"]
mod small_u32;
#[cfg(target_arch = "x86_64")]
#[path = "small_u64.rs"]
mod small_u64;
#[cfg(target_arch = "x86_64")]
// Small-dominant exact 64-bit primitives: pack low bytes, map small ranks, then
// classify/write only wide values in ascending order. No chunk-sized symbol cache.
#[inline(never)]
fn encode_small_u64_blocks(
    values: &[u64],
    tree: IntTree,
    counts: &[u64; MAX_SYMS],
    block_shift: u8,
    fill_sym: u8,
    opts: PivcoOptions,
) -> Result<EncodedPivcoBuffers> {
    let n = values.len();
    let block_values = 1usize << block_shift;
    let num_blocks = n.div_ceil(block_values);
    debug_assert!(n > 0 && tree.has_extra_bits());
    let coded_bits: u64 = counts
        .iter()
        .zip(tree.tree().code_lens())
        .map(|(&c, l)| c * u64::from(l))
        .sum();
    let raw_bits: u64 = counts[32..]
        .iter()
        .enumerate()
        .map(|(i, &c)| c * u64::from(4 + (i as u8 >> 1)))
        .sum();
    let mut tree_payload = Vec::with_capacity(coded_bits.div_ceil(8) as usize + num_blocks * 16);
    let mut block_headers = Vec::with_capacity((num_blocks + 1) * 2);
    let mut writer = BitWriter::with_capacity(raw_bits.div_ceil(64) as usize + num_blocks);
    let mut scratch = EncodeScratch::new(block_values);
    for block in values.chunks(block_values) {
        let tree_start = u32::try_from(tree_payload.len())
            .map_err(|_| pivco_err!("Pivco tree_payload exceeds 4 GiB u32 offset limit"))?;
        let raw_start = u32::try_from(writer.words.len())
            .map_err(|_| pivco_err!("Pivco raw_bits exceeds 32 GiB u32 word-offset limit"))?;
        small_u64::populate(
            block,
            fill_sym,
            &tree.sym_to_rank,
            &mut scratch.ranks_root[..block.len()],
            &mut writer,
        );
        writer.finish_word_aligned();
        encode_block_ranks(
            false,
            &tree,
            &mut scratch.ranks_root[..block.len() + PARTITION_SLACK],
            block.len(),
            opts.pha_enabled,
            &mut scratch.bm_scratch,
            &mut scratch.rans_words,
            &mut scratch.part_arena,
            &mut scratch.hdr_buf,
            &mut tree_payload,
        )?;
        PivcoBlockOffset {
            tree_byte_offset: tree_start,
            raw_word_offset: raw_start,
        }
        .write_into(true, &mut block_headers);
    }
    PivcoBlockOffset {
        tree_byte_offset: u32::try_from(tree_payload.len())
            .map_err(|_| pivco_err!("Pivco tree_payload exceeds 4 GiB u32 offset limit"))?,
        raw_word_offset: u32::try_from(writer.words.len())
            .map_err(|_| pivco_err!("Pivco raw_bits exceeds 32 GiB u32 word-offset limit"))?,
    }
    .write_into(true, &mut block_headers);
    Ok(EncodedPivcoBuffers {
        block_shift,
        last_block_len: ((n - 1) % block_values + 1) as u16,
        tree,
        features: FormatFeatures::NONE,
        block_headers,
        tree_payload,
        raw_bits: writer.words,
    })
}

// Preserve the legacy dispatch call's signature and result type.
#[inline(never)]
fn encode_prebinned_unsigned<T>(
    values: &[T],
    block_shift: u8,
    opts: PivcoOptions,
) -> Result<EncodedPivcoBuffers>
where
    T: Copy + AsPrimitive<i64> + AsPrimitive<u64>,
{
    encode_prebinned::<T, false, false>(values, block_shift, opts)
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
    if matches!(validity, Validity::AllValid)
        && len >= 8192
        && (core::any::TypeId::of::<T>() == core::any::TypeId::of::<u8>()
            || (is_signed && core::any::TypeId::of::<T>() == core::any::TypeId::of::<i8>()))
    {
        // SAFETY: Exact TypeId is u8 or i8, both one-byte/alignment-one primitives.
        // Reading the representation is safe before sign validation; for i8 any
        // observed byte >=128 is rejected before its value is encoded.
        let bytes = unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), len) };
        let mut value_counts = [0u64; 256];
        crate::tree::accumulate_histogram(bytes, &mut value_counts);
        if core::any::TypeId::of::<T>() == core::any::TypeId::of::<i8>() {
            pivco_ensure!(
                value_counts[128..].iter().all(|&count| count == 0),
                "Pivco::encode requires non-negative integer values; wrap negative arrays with ZigZag"
            );
        }
        let mut counts = [0u64; MAX_SYMS];
        for (value, &count) in value_counts.iter().enumerate() {
            counts[pow2_sym_and_ebits(value as u64).0] += count;
        }
        let mut fill_sym = 0u8;
        let mut best = 0u64;
        for (sym, &count) in counts[..32].iter().enumerate() {
            if count > best {
                best = count;
                fill_sym = sym as u8;
            }
        }
        return Ok((counts, fill_sym));
    }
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
    part_arena: Vec<u8>,
    bm_scratch: [u8; 2 * MAX_BM_BYTES],
    rans_words: Vec<u16>,
    hdr_buf: Vec<u8>,
    bit_writer: BitWriter,
}

impl EncodeScratch {
    fn new(block_values: usize) -> Self {
        Self {
            ranks_root: vec![0u8; block_values + PARTITION_SLACK],
            part_arena: vec![0u8; 2 * (block_values + PARTITION_SLACK)],
            bm_scratch: [0u8; 2 * MAX_BM_BYTES],
            rans_words: Vec::with_capacity(block_values / 16),
            hdr_buf: Vec::with_capacity(64),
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
        self.bit_writer.lo = 0;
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
            false,
            tree,
            &mut self.ranks_root[..block_len + PARTITION_SLACK],
            block_len,
            pha_enabled,
            &mut self.bm_scratch,
            &mut self.rans_words,
            &mut self.part_arena,
            &mut self.hdr_buf,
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
                for (dst, &v) in ranks_out.iter_mut().zip(slice) {
                    let u = if is_signed {
                        AsPrimitive::<i64>::as_(v) as u64
                    } else {
                        AsPrimitive::<u64>::as_(v)
                    };
                    let (sym, ebits, raw) = encode_pow2_bin(u);
                    *dst = sym_to_rank[usize::from(sym)];
                    if ebits > 0 {
                        bit_writer.write(raw, ebits);
                    }
                }
                bit_writer.finish_word_aligned();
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

// Keep the fallback encoder's block loop separate from the staged path.
#[inline(never)]
fn encode_prebinned<T, const SIGNED: bool, const MIXED: bool>(
    values: &[T],
    block_shift: u8,
    opts: PivcoOptions,
) -> Result<EncodedPivcoBuffers>
where
    T: Copy + AsPrimitive<i64> + AsPrimitive<u64>,
{
    let len = values.len();
    let block_values = 1usize << block_shift;
    let num_blocks = len.div_ceil(block_values);
    let binned = if MIXED {
        prebin_mixed::<T, SIGNED>(values, block_values)?
    } else if SIGNED {
        prebin_signed(values, block_values)?
    } else {
        prebin_unsigned(values, block_values)
    };
    let max_sym = binned.counts.iter().rposition(|&n| n != 0).unwrap_or(0) as u8;
    let tree = IntTree::new(build_tree(&binned.counts, opts, block_values));
    let has_extra_bits = tree.has_extra_bits();
    let coded_tree_bits: u64 = binned
        .counts
        .iter()
        .zip(tree.tree().code_lens())
        .map(|(&c, l)| c * u64::from(l))
        .sum();
    let mut tree_payload =
        Vec::with_capacity(coded_tree_bits.div_ceil(8) as usize + num_blocks * 16);
    let mut block_headers =
        Vec::with_capacity((num_blocks + 1) * if has_extra_bits { 2 } else { 1 });
    let mut scratch = EncodeScratch::new(block_values);
    for (block_idx, symbols) in binned.symbols.chunks(block_values).enumerate() {
        let n = symbols.len();
        let tree_byte_offset = u32::try_from(tree_payload.len())
            .map_err(|_| pivco_err!("Pivco tree_payload exceeds 4 GiB u32 offset limit"))?;
        let raw_word_offset = u32::try_from(binned.raw_starts[block_idx])
            .map_err(|_| pivco_err!("Pivco raw_bits exceeds 32 GiB u32 word-offset limit"))?;
        crate::simd::map_bytes_lut_bounded(
            symbols,
            &tree.sym_to_rank,
            max_sym,
            &mut scratch.ranks_root[..n],
        );
        encode_block_ranks(
            false,
            &tree,
            &mut scratch.ranks_root[..n + PARTITION_SLACK],
            n,
            opts.pha_enabled,
            &mut scratch.bm_scratch,
            &mut scratch.rans_words,
            &mut scratch.part_arena,
            &mut scratch.hdr_buf,
            &mut tree_payload,
        )?;
        PivcoBlockOffset {
            tree_byte_offset,
            raw_word_offset,
        }
        .write_into(has_extra_bits, &mut block_headers);
    }
    PivcoBlockOffset {
        tree_byte_offset: u32::try_from(tree_payload.len())
            .map_err(|_| pivco_err!("Pivco tree_payload exceeds 4 GiB u32 offset limit"))?,
        raw_word_offset: u32::try_from(binned.raw_words.len())
            .map_err(|_| pivco_err!("Pivco raw_bits exceeds 32 GiB u32 word-offset limit"))?,
    }
    .write_into(has_extra_bits, &mut block_headers);
    Ok(EncodedPivcoBuffers {
        block_shift,
        last_block_len: ((len - 1) % block_values + 1) as u16,
        tree,
        features: FormatFeatures::NONE,
        block_headers,
        tree_payload,
        raw_bits: binned.raw_words,
    })
}
#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn encode_prebinned_modal(
    values: &[u64],
    modal: u8,
    is_signed: bool,
    block_shift: u8,
    opts: PivcoOptions,
) -> Result<EncodedPivcoBuffers> {
    let len = values.len();
    let block_values = 1usize << block_shift;
    let num_blocks = len.div_ceil(block_values);
    let binned = small_u64::stage(values, modal, is_signed, block_values)?;
    let max_sym = binned.counts.iter().rposition(|&n| n != 0).unwrap_or(0) as u8;
    let tree = IntTree::new(build_tree(&binned.counts, opts, block_values));
    let has_extra_bits = tree.has_extra_bits();
    let coded_tree_bits: u64 = binned
        .counts
        .iter()
        .zip(tree.tree().code_lens())
        .map(|(&c, l)| c * u64::from(l))
        .sum();
    let mut tree_payload =
        Vec::with_capacity(coded_tree_bits.div_ceil(8) as usize + num_blocks * 16);
    let mut block_headers =
        Vec::with_capacity((num_blocks + 1) * if has_extra_bits { 2 } else { 1 });
    let mut scratch = EncodeScratch::new(block_values);
    for (block_idx, symbols) in binned.symbols.chunks(block_values).enumerate() {
        let n = symbols.len();
        let tree_byte_offset = u32::try_from(tree_payload.len())
            .map_err(|_| pivco_err!("Pivco tree_payload exceeds 4 GiB u32 offset limit"))?;
        let raw_word_offset = u32::try_from(binned.raw_starts[block_idx])
            .map_err(|_| pivco_err!("Pivco raw_bits exceeds 32 GiB u32 word-offset limit"))?;
        crate::simd::map_bytes_lut_bounded(
            symbols,
            &tree.sym_to_rank,
            max_sym,
            &mut scratch.ranks_root[..n],
        );
        encode_block_ranks(
            false,
            &tree,
            &mut scratch.ranks_root[..n + PARTITION_SLACK],
            n,
            opts.pha_enabled,
            &mut scratch.bm_scratch,
            &mut scratch.rans_words,
            &mut scratch.part_arena,
            &mut scratch.hdr_buf,
            &mut tree_payload,
        )?;
        PivcoBlockOffset {
            tree_byte_offset,
            raw_word_offset,
        }
        .write_into(has_extra_bits, &mut block_headers);
    }
    PivcoBlockOffset {
        tree_byte_offset: u32::try_from(tree_payload.len())
            .map_err(|_| pivco_err!("Pivco tree_payload exceeds 4 GiB u32 offset limit"))?,
        raw_word_offset: u32::try_from(binned.raw_words.len())
            .map_err(|_| pivco_err!("Pivco raw_bits exceeds 32 GiB u32 word-offset limit"))?,
    }
    .write_into(has_extra_bits, &mut block_headers);
    Ok(EncodedPivcoBuffers {
        block_shift,
        last_block_len: ((len - 1) % block_values + 1) as u16,
        tree,
        features: FormatFeatures::NONE,
        block_headers,
        tree_payload,
        raw_bits: binned.raw_words,
    })
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn encode_prebinned_modal32(
    values: &[u32],
    modal: u8,
    is_signed: bool,
    block_shift: u8,
    opts: PivcoOptions,
) -> Result<EncodedPivcoBuffers> {
    let len = values.len();
    let block_values = 1usize << block_shift;
    let num_blocks = len.div_ceil(block_values);
    let binned = small_u32::stage(values, modal, is_signed, block_values)?;
    let max_sym = binned.counts.iter().rposition(|&n| n != 0).unwrap_or(0) as u8;
    let tree = IntTree::new(build_tree(&binned.counts, opts, block_values));
    let has_extra_bits = tree.has_extra_bits();
    let coded_tree_bits: u64 = binned
        .counts
        .iter()
        .zip(tree.tree().code_lens())
        .map(|(&c, l)| c * u64::from(l))
        .sum();
    let mut tree_payload =
        Vec::with_capacity(coded_tree_bits.div_ceil(8) as usize + num_blocks * 16);
    let mut block_headers =
        Vec::with_capacity((num_blocks + 1) * if has_extra_bits { 2 } else { 1 });
    let mut scratch = EncodeScratch::new(block_values);
    for (block_idx, symbols) in binned.symbols.chunks(block_values).enumerate() {
        let n = symbols.len();
        let tree_byte_offset = u32::try_from(tree_payload.len())
            .map_err(|_| pivco_err!("Pivco tree_payload exceeds 4 GiB u32 offset limit"))?;
        let raw_word_offset = u32::try_from(binned.raw_starts[block_idx])
            .map_err(|_| pivco_err!("Pivco raw_bits exceeds 32 GiB u32 word-offset limit"))?;
        crate::simd::map_bytes_lut_bounded(
            symbols,
            &tree.sym_to_rank,
            max_sym,
            &mut scratch.ranks_root[..n],
        );
        encode_block_ranks(
            false,
            &tree,
            &mut scratch.ranks_root[..n + PARTITION_SLACK],
            n,
            opts.pha_enabled,
            &mut scratch.bm_scratch,
            &mut scratch.rans_words,
            &mut scratch.part_arena,
            &mut scratch.hdr_buf,
            &mut tree_payload,
        )?;
        PivcoBlockOffset {
            tree_byte_offset,
            raw_word_offset,
        }
        .write_into(has_extra_bits, &mut block_headers);
    }
    PivcoBlockOffset {
        tree_byte_offset: u32::try_from(tree_payload.len())
            .map_err(|_| pivco_err!("Pivco tree_payload exceeds 4 GiB u32 offset limit"))?,
        raw_word_offset: u32::try_from(binned.raw_words.len())
            .map_err(|_| pivco_err!("Pivco raw_bits exceeds 32 GiB u32 word-offset limit"))?,
    }
    .write_into(has_extra_bits, &mut block_headers);
    Ok(EncodedPivcoBuffers {
        block_shift,
        last_block_len: ((len - 1) % block_values + 1) as u16,
        tree,
        features: FormatFeatures::NONE,
        block_headers,
        tree_payload,
        raw_bits: binned.raw_words,
    })
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn encode_prebinned_modal16(
    values: &[u16],
    modal: u8,
    is_signed: bool,
    block_shift: u8,
    opts: PivcoOptions,
) -> Result<EncodedPivcoBuffers> {
    let len = values.len();
    let block_values = 1usize << block_shift;
    let num_blocks = len.div_ceil(block_values);
    let binned = small_u16::stage(values, modal, is_signed, block_values)?;
    let max_sym = binned.counts.iter().rposition(|&n| n != 0).unwrap_or(0) as u8;
    let tree = IntTree::new(build_tree(&binned.counts, opts, block_values));
    let has_extra_bits = tree.has_extra_bits();
    let coded_tree_bits: u64 = binned
        .counts
        .iter()
        .zip(tree.tree().code_lens())
        .map(|(&c, l)| c * u64::from(l))
        .sum();
    let mut tree_payload =
        Vec::with_capacity(coded_tree_bits.div_ceil(8) as usize + num_blocks * 16);
    let mut block_headers =
        Vec::with_capacity((num_blocks + 1) * if has_extra_bits { 2 } else { 1 });
    let mut scratch = EncodeScratch::new(block_values);
    for (block_idx, symbols) in binned.symbols.chunks(block_values).enumerate() {
        let n = symbols.len();
        let tree_byte_offset = u32::try_from(tree_payload.len())
            .map_err(|_| pivco_err!("Pivco tree_payload exceeds 4 GiB u32 offset limit"))?;
        let raw_word_offset = u32::try_from(binned.raw_starts[block_idx])
            .map_err(|_| pivco_err!("Pivco raw_bits exceeds 32 GiB u32 word-offset limit"))?;
        crate::simd::map_bytes_lut_bounded(
            symbols,
            &tree.sym_to_rank,
            max_sym,
            &mut scratch.ranks_root[..n],
        );
        encode_block_ranks(
            false,
            &tree,
            &mut scratch.ranks_root[..n + PARTITION_SLACK],
            n,
            opts.pha_enabled,
            &mut scratch.bm_scratch,
            &mut scratch.rans_words,
            &mut scratch.part_arena,
            &mut scratch.hdr_buf,
            &mut tree_payload,
        )?;
        PivcoBlockOffset {
            tree_byte_offset,
            raw_word_offset,
        }
        .write_into(has_extra_bits, &mut block_headers);
    }
    PivcoBlockOffset {
        tree_byte_offset: u32::try_from(tree_payload.len())
            .map_err(|_| pivco_err!("Pivco tree_payload exceeds 4 GiB u32 offset limit"))?,
        raw_word_offset: u32::try_from(binned.raw_words.len())
            .map_err(|_| pivco_err!("Pivco raw_bits exceeds 32 GiB u32 word-offset limit"))?,
    }
    .write_into(has_extra_bits, &mut block_headers);
    Ok(EncodedPivcoBuffers {
        block_shift,
        last_block_len: ((len - 1) % block_values + 1) as u16,
        tree,
        features: FormatFeatures::NONE,
        block_headers,
        tree_payload,
        raw_bits: binned.raw_words,
    })
}
struct Prebinned {
    symbols: Vec<u8>,
    raw_words: Vec<u64>,
    raw_starts: Vec<usize>,
    counts: [u64; MAX_SYMS],
}

/// # Safety
/// used is within spare; bits<64, 1<=width<=62 and raw fits width bits.
#[inline]
unsafe fn write_prebin_raw(
    spare: &mut [core::mem::MaybeUninit<u64>],
    used: &mut usize,
    lo: &mut u64,
    bits: &mut u32,
    raw: u64,
    width: u8,
) {
    let b = *bits;
    let low = *lo | (raw << b);
    let next = b + u32::from(width);
    if next >= 64 {
        // SAFETY: The caller reserves one word per block value and used is in bounds.
        unsafe {
            spare.get_unchecked_mut(*used).write(low.to_le());
        }
        *used += 1;
        // next>=64 and width<=62 imply 2<=b<=63, so 1<=64-b<=62.
        *lo = raw >> (64 - b);
        *bits = next - 64;
    } else {
        *lo = low;
        *bits = next;
    }
}

#[inline(never)]
fn prebin_unsigned<T>(values: &[T], block_values: usize) -> Prebinned
where
    T: Copy + AsPrimitive<u64>,
{
    let mut symbols = vec![0u8; values.len()];
    let mut raw_starts = Vec::with_capacity(values.len().div_ceil(block_values) + 1);
    let mut words = Vec::<u64>::with_capacity(values.len().div_ceil(4));
    let mut stripes = [[0u64; MAX_SYMS]; 4];
    for (src, dst) in values
        .chunks(block_values)
        .zip(symbols.chunks_mut(block_values))
    {
        let start = words.len();
        raw_starts.push(start);
        // Each value contributes at most 62 bits. A block of n values therefore
        // needs at most n complete-or-partial words, including its alignment tail.
        words.reserve(src.len());
        let spare = &mut words.spare_capacity_mut()[..src.len()];
        let mut produced = 0usize;
        let mut lo = 0u64;
        let mut bits = 0u32;
        let (quads, tail) = src.as_chunks::<4>();
        let (outs, out_tail) = dst.as_chunks_mut::<4>();
        for (q, out) in quads.iter().zip(outs) {
            for i in 0..4 {
                let (sym, width, raw) = encode_pow2_bin(AsPrimitive::<u64>::as_(q[i]));
                out[i] = sym;
                stripes[i][usize::from(sym)] += 1;
                if width != 0 {
                    // SAFETY: Before value j, produced<=j<src.len()==spare.len().
                    // Values have <=62 bits and the accumulator has <64 pending.
                    unsafe {
                        write_prebin_raw(spare, &mut produced, &mut lo, &mut bits, raw, width);
                    }
                }
            }
        }
        for (&value, out) in tail.iter().zip(out_tail) {
            let (sym, width, raw) = encode_pow2_bin(AsPrimitive::<u64>::as_(value));
            *out = sym;
            stripes[0][usize::from(sym)] += 1;
            if width != 0 {
                // SAFETY: The same per-value capacity and bit-width proof applies.
                unsafe {
                    write_prebin_raw(spare, &mut produced, &mut lo, &mut bits, raw, width);
                }
            }
        }
        if bits > 0 {
            spare[produced].write(lo.to_le());
            produced += 1;
        }
        // SAFETY: Each increment follows an initialized word. A final partial
        // word is initialized above; produced<=src.len(), within reserved capacity.
        unsafe {
            words.set_len(start + produced);
        }
    }
    raw_starts.push(words.len());
    if words.len() < words.capacity() / 8 {
        words.shrink_to_fit();
    }
    let mut counts = [0u64; MAX_SYMS];
    for (i, n) in counts.iter_mut().enumerate() {
        *n = stripes[0][i] + stripes[1][i] + stripes[2][i] + stripes[3][i];
    }
    Prebinned {
        symbols,
        raw_words: words,
        raw_starts,
        counts,
    }
}

#[inline(never)]
fn prebin_signed<T>(values: &[T], block_values: usize) -> Result<Prebinned>
where
    T: Copy + AsPrimitive<i64> + AsPrimitive<u64>,
{
    let mut symbols = vec![0u8; values.len()];
    let mut raw_starts = Vec::with_capacity(values.len().div_ceil(block_values) + 1);
    let mut words = Vec::<u64>::with_capacity(values.len().div_ceil(4));
    let mut stripes = [[0u64; MAX_SYMS]; 4];
    for (src, dst) in values
        .chunks(block_values)
        .zip(symbols.chunks_mut(block_values))
    {
        let start = words.len();
        raw_starts.push(start);
        // Each value contributes at most 62 bits. A block of n values therefore
        // needs at most n complete-or-partial words, including its alignment tail.
        words.reserve(src.len());
        let spare = &mut words.spare_capacity_mut()[..src.len()];
        let mut produced = 0usize;
        let mut lo = 0u64;
        let mut bits = 0u32;
        let (quads, tail) = src.as_chunks::<4>();
        let (outs, out_tail) = dst.as_chunks_mut::<4>();
        for (q, out) in quads.iter().zip(outs) {
            {
                let signed = AsPrimitive::<i64>::as_(q[0])
                    | AsPrimitive::<i64>::as_(q[1])
                    | AsPrimitive::<i64>::as_(q[2])
                    | AsPrimitive::<i64>::as_(q[3]);
                pivco_ensure!(
                    signed >= 0,
                    "Pivco::encode requires non-negative integer values; wrap negative arrays with ZigZag"
                );
            }
            for i in 0..4 {
                let (sym, width, raw) = encode_pow2_bin(AsPrimitive::<i64>::as_(q[i]) as u64);
                out[i] = sym;
                stripes[i][usize::from(sym)] += 1;
                if width != 0 {
                    // SAFETY: Before value j, produced<=j<src.len()==spare.len().
                    // Values have <=62 bits and the accumulator has <64 pending.
                    unsafe {
                        write_prebin_raw(spare, &mut produced, &mut lo, &mut bits, raw, width);
                    }
                }
            }
        }
        for (&value, out) in tail.iter().zip(out_tail) {
            {
                let signed = AsPrimitive::<i64>::as_(value);
                pivco_ensure!(
                    signed >= 0,
                    "Pivco::encode requires non-negative integer values (got {signed}); wrap negative arrays with ZigZag"
                );
            }
            let (sym, width, raw) = encode_pow2_bin(AsPrimitive::<i64>::as_(value) as u64);
            *out = sym;
            stripes[0][usize::from(sym)] += 1;
            if width != 0 {
                // SAFETY: The same per-value capacity and bit-width proof applies.
                unsafe {
                    write_prebin_raw(spare, &mut produced, &mut lo, &mut bits, raw, width);
                }
            }
        }
        if bits > 0 {
            spare[produced].write(lo.to_le());
            produced += 1;
        }
        // SAFETY: Each increment follows an initialized word. A final partial
        // word is initialized above; produced<=src.len(), within reserved capacity.
        unsafe {
            words.set_len(start + produced);
        }
    }
    raw_starts.push(words.len());
    if words.len() < words.capacity() / 8 {
        words.shrink_to_fit();
    }
    let mut counts = [0u64; MAX_SYMS];
    for (i, n) in counts.iter_mut().enumerate() {
        *n = stripes[0][i] + stripes[1][i] + stripes[2][i] + stripes[3][i];
    }
    Ok(Prebinned {
        symbols,
        raw_words: words,
        raw_starts,
        counts,
    })
}

#[inline(never)]
fn prebin_mixed<T, const SIGNED: bool>(values: &[T], block_values: usize) -> Result<Prebinned>
where
    T: Copy + AsPrimitive<i64> + AsPrimitive<u64>,
{
    let mut symbols = vec![0u8; values.len()];
    let mut raw_starts = Vec::with_capacity(values.len().div_ceil(block_values) + 1);
    // Mixed prefixes use block-sized initial raw storage; every value is still counted.
    let mut words = Vec::<u64>::new();
    let mut stripes = [[0u64; MAX_SYMS]; 4];
    for (src, dst) in values
        .chunks(block_values)
        .zip(symbols.chunks_mut(block_values))
    {
        let start = words.len();
        raw_starts.push(start);
        // Each value contributes at most 62 bits. A block of n values therefore
        // needs at most n complete-or-partial words, including its alignment tail.
        words.reserve(src.len());
        let spare = &mut words.spare_capacity_mut()[..src.len()];
        let mut produced = 0usize;
        let mut lo = 0u64;
        let mut bits = 0u32;
        let (quads, tail) = src.as_chunks::<4>();
        let (outs, out_tail) = dst.as_chunks_mut::<4>();
        for (q, out) in quads.iter().zip(outs) {
            let converted = q.map(|value| {
                if SIGNED {
                    AsPrimitive::<i64>::as_(value) as u64
                } else {
                    AsPrimitive::<u64>::as_(value)
                }
            });
            let combined = converted[0] | converted[1] | converted[2] | converted[3];
            if SIGNED {
                pivco_ensure!(
                    combined as i64 >= 0,
                    "Pivco::encode requires non-negative integer values; wrap negative arrays with ZigZag"
                );
            }
            if combined < 32 {
                for i in 0..4 {
                    out[i] = converted[i] as u8;
                    stripes[i][converted[i] as usize] += 1;
                }
                continue;
            }
            for i in 0..4 {
                let (sym, width, raw) = encode_pow2_bin(converted[i]);
                out[i] = sym;
                stripes[i][usize::from(sym)] += 1;
                if width != 0 {
                    // SAFETY: Before value j, produced<=j<src.len()==spare.len().
                    // Values have <=62 bits and the accumulator has <64 pending.
                    unsafe {
                        write_prebin_raw(spare, &mut produced, &mut lo, &mut bits, raw, width);
                    }
                }
            }
        }
        for (&value, out) in tail.iter().zip(out_tail) {
            let value = if SIGNED {
                let signed = AsPrimitive::<i64>::as_(value);
                pivco_ensure!(
                    signed >= 0,
                    "Pivco::encode requires non-negative integer values (got {signed}); wrap negative arrays with ZigZag"
                );
                signed as u64
            } else {
                AsPrimitive::<u64>::as_(value)
            };
            let (sym, width, raw) = encode_pow2_bin(value);
            *out = sym;
            stripes[0][usize::from(sym)] += 1;
            if width != 0 {
                // SAFETY: The same per-value capacity and bit-width proof applies.
                unsafe {
                    write_prebin_raw(spare, &mut produced, &mut lo, &mut bits, raw, width);
                }
            }
        }
        if bits > 0 {
            spare[produced].write(lo.to_le());
            produced += 1;
        }
        // SAFETY: Each increment follows an initialized word. A final partial
        // word is initialized above; produced<=src.len(), within reserved capacity.
        unsafe {
            words.set_len(start + produced);
        }
    }
    raw_starts.push(words.len());
    if words.len() < words.capacity() / 8 {
        words.shrink_to_fit();
    }
    let mut counts = [0u64; MAX_SYMS];
    for (i, n) in counts.iter_mut().enumerate() {
        *n = stripes[0][i] + stripes[1][i] + stripes[2][i] + stripes[3][i];
    }
    Ok(Prebinned {
        symbols,
        raw_words: words,
        raw_starts,
        counts,
    })
}

#[cfg(test)]
mod prebin_tests {
    use super::{MAX_SYMS, prebin_mixed as prebin};
    use alloc::vec::Vec;

    #[test]
    fn prebin_matches_independent_symbol_and_word_oracle() {
        for block_values in [1024usize, 4096, 8192] {
            for len in [0usize, 1, 7, 8, 9, 1023, 1024, 1025, 8193] {
                for pattern in 0..4 {
                    let values: Vec<u64> = (0..len)
                        .map(|i| match pattern {
                            0 => (i & 31) as u64,
                            1 => u64::MAX >> (i & 63),
                            2 => {
                                if i < 8 {
                                    u64::MAX
                                } else {
                                    (i & 31) as u64
                                }
                            }
                            _ => u64::MAX.wrapping_mul(i as u64 + 1),
                        })
                        .collect();
                    let actual = prebin::<_, false>(&values, block_values).unwrap();
                    let mut symbols = Vec::new();
                    let mut words = Vec::<u64>::new();
                    let mut starts = Vec::new();
                    let mut counts = [0u64; MAX_SYMS];
                    for block in values.chunks(block_values) {
                        starts.push(words.len());
                        let base = words.len();
                        let mut bit = 0usize;
                        for &v in block {
                            let (sym, width) = if v < 32 {
                                (v as usize, 0)
                            } else {
                                let power = 63 - v.leading_zeros() as usize;
                                (
                                    32 + 2 * (power - 5) + ((v >> (power - 1)) as usize - 2),
                                    power - 1,
                                )
                            };
                            symbols.push(sym as u8);
                            counts[sym] += 1;
                            for b in 0..width {
                                if base + bit / 64 == words.len() {
                                    words.push(0);
                                }
                                if (v >> b) & 1 != 0 {
                                    words[base + bit / 64] |= (1u64 << (bit & 63)).to_le();
                                }
                                bit += 1;
                            }
                        }
                    }
                    starts.push(words.len());
                    assert_eq!(actual.symbols, symbols);
                    assert_eq!(actual.counts, counts);
                    assert_eq!(actual.raw_words, words);
                    assert_eq!(actual.raw_starts, starts);
                }
            }
        }
    }
}
#[cfg(test)]
mod prebin_wire_tests {
    use super::{Validity, encode_primitive_slice};
    use crate::PivcoOptions;
    use alloc::vec;
    use alloc::vec::Vec;
    use num_traits::AsPrimitive;

    fn check<T>(values: &[T], is_signed: bool)
    where
        T: Copy + AsPrimitive<i64> + AsPrimitive<u64>,
    {
        // All-one validity forces the existing nullable encoder while representing
        // exactly the same values. Compare every serialized component, not round trips.
        let valid = vec![0xff; (values.len() + 5).div_ceil(8)];
        for shift in [10, 11, 12, 13] {
            for mut opts in [
                PivcoOptions::ph(),
                PivcoOptions::pha(),
                PivcoOptions::op_pha(),
            ] {
                opts.block_shift = shift;
                for flat in [false, true] {
                    opts.allow_flat = flat;
                    let a = encode_primitive_slice(values, is_signed, Validity::AllValid, opts)
                        .unwrap();
                    let b = encode_primitive_slice(
                        values,
                        is_signed,
                        Validity::Bitmask {
                            bytes: &valid,
                            bit_offset: 5,
                        },
                        opts,
                    )
                    .unwrap();
                    assert_eq!(a.tree.to_bytes(), b.tree.to_bytes());
                    assert_eq!(a.block_headers, b.block_headers);
                    assert_eq!(a.tree_payload, b.tree_payload);
                    assert_eq!(a.raw_bits, b.raw_bits);
                    assert_eq!(a.features, b.features);
                    assert_eq!(a.block_shift, b.block_shift);
                    assert_eq!(a.last_block_len, b.last_block_len);
                }
            }
        }
    }
    #[test]
    fn prebinned_public_buffers_match_all_one_validity_fallback() {
        for n in [0, 1, 7, 8, 31, 1023, 1024, 1025, 4095, 4096, 4097, 8193] {
            let mut state = 0x9e37_79b9_7f4a_7c15_u64;
            let wide: Vec<u64> = (0..n)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state
                })
                .collect();
            check(&wide, false);
            check(&wide.iter().map(|&x| x as u8).collect::<Vec<_>>(), false);
            check(&wide.iter().map(|&x| x as u16).collect::<Vec<_>>(), false);
            check(&wide.iter().map(|&x| x as u32).collect::<Vec<_>>(), false);
            let prefix: Vec<u64> = wide
                .iter()
                .enumerate()
                .map(|(i, &x)| if i < 8 { x } else { x & 31 })
                .collect();
            check(&prefix, false);
            let constant = vec![u64::MAX; n];
            check(&constant, false);
        }
    }

    #[test]
    fn signed_prebin_matches_fallback_and_rejects_late_negatives() {
        for n in [1024, 1025, 4096, 4097, 8193] {
            let values: Vec<i64> = (0..n).map(|i| (i64::MAX >> (i % 59)) | 32).collect();
            check(&values, true);
            check(
                &values
                    .iter()
                    .map(|&x| (x as i32 & i32::MAX) | 32)
                    .collect::<Vec<_>>(),
                true,
            );
            check(
                &values
                    .iter()
                    .map(|&x| (x as i16 & i16::MAX) | 32)
                    .collect::<Vec<_>>(),
                true,
            );
            check(
                &values
                    .iter()
                    .map(|&x| (x as i8 & i8::MAX) | 32)
                    .collect::<Vec<_>>(),
                true,
            );
            for pos in [0, 7, 8, 1023, n - 1] {
                let mut bad = values.clone();
                bad[pos] = -1;
                assert!(
                    encode_primitive_slice(&bad, true, Validity::AllValid, PivcoOptions::ph())
                        .is_err()
                );
            }
            let mut bad_u64 = values.iter().map(|&x| x as u64).collect::<Vec<_>>();
            bad_u64[n - 1] = u64::MAX;
            assert!(
                encode_primitive_slice(&bad_u64, true, Validity::AllValid, PivcoOptions::ph())
                    .is_err()
            );
        }
    }

    #[test]
    fn signed_stage_uses_signed_conversion_for_custom_as_primitive() {
        #[derive(Clone, Copy)]
        struct SplitCast(u64);
        impl AsPrimitive<i64> for SplitCast {
            fn as_(self) -> i64 {
                (self.0 & i64::MAX as u64) as i64
            }
        }
        impl AsPrimitive<u64> for SplitCast {
            fn as_(self) -> u64 {
                self.0 ^ (1u64 << 63)
            }
        }
        for len in [1024, 1025] {
            for prefix_kind in 0..3 {
                let values: Vec<_> = (0..len)
                    .map(|i| {
                        SplitCast(
                            ((i as u64) & 127)
                                | if prefix_kind == 1 || (prefix_kind == 2 && i == 0) {
                                    32
                                } else {
                                    0
                                },
                        )
                    })
                    .collect();
                check(&values, true);
                check(&values, false);
            }
        }
    }
    #[test]
    fn small_byte_lut_matches_original_nullable_wire_and_raw_boundaries() {
        for n in [1024_usize, 1025, 1087, 1088, 8193] {
            for pattern in 0..5 {
                let values: Vec<u8> = (0..n)
                    .map(|i| {
                        if i < 8 {
                            (i & 31) as u8
                        } else {
                            match pattern {
                                0 => {
                                    if i + 1 == n {
                                        255
                                    } else {
                                        0
                                    }
                                }
                                1 => {
                                    if i % 17 == 0 {
                                        255
                                    } else {
                                        (i & 31) as u8
                                    }
                                }
                                2 => {
                                    if i % 2 == 0 {
                                        255
                                    } else {
                                        0
                                    }
                                }
                                3 => (i.wrapping_mul(151)) as u8,
                                _ => {
                                    if i % 19 == 0 {
                                        64
                                    } else {
                                        (i & 31) as u8
                                    }
                                }
                            }
                        }
                    })
                    .collect();
                check(&values, false);
                check(&values, true);
                let signed: Vec<i8> = values.iter().map(|&v| (v & 127) as i8).collect();
                check(&signed, true);
                // Negative i8 interpreted as unsigned must retain its full u64 cast.
                let unsigned_signed: Vec<i8> = values.iter().map(|&v| v as i8).collect();
                check(&unsigned_signed, false);
            }
        }
    }
    #[test]
    fn byte_value_histogram_matches_nullable_scalar_bins_and_sign_checks() {
        for n in [8192_usize, 8193, 65537] {
            let mask = vec![0xff; (n + 7).div_ceil(8)];
            let validity = Validity::Bitmask {
                bytes: &mask,
                bit_offset: 7,
            };
            for pattern in 0..4 {
                let values: Vec<u8> = (0..n)
                    .map(|i| match pattern {
                        0 => (i & 31) as u8,
                        1 => {
                            if i + 1 == n {
                                255
                            } else {
                                0
                            }
                        }
                        2 => {
                            if i % 17 == 0 {
                                255
                            } else {
                                (i & 31) as u8
                            }
                        }
                        _ => (i.wrapping_mul(151)) as u8,
                    })
                    .collect();
                for signed in [false, true] {
                    assert_eq!(
                        super::count_chunk_symbols(&values, signed, Validity::AllValid).unwrap(),
                        super::count_chunk_symbols(&values, signed, validity).unwrap()
                    );
                }
                let mut signed: Vec<i8> = values.iter().map(|&v| (v & 127) as i8).collect();
                assert_eq!(
                    super::count_chunk_symbols(&signed, true, Validity::AllValid).unwrap(),
                    super::count_chunk_symbols(&signed, true, validity).unwrap()
                );
                for i in [0, n - 1] {
                    let old = signed[i];
                    signed[i] = -1;
                    assert!(super::count_chunk_symbols(&signed, true, Validity::AllValid).is_err());
                    assert_eq!(
                        super::count_chunk_symbols(&signed, false, Validity::AllValid).unwrap(),
                        super::count_chunk_symbols(&signed, false, validity).unwrap()
                    );
                    signed[i] = old;
                }
            }
        }
    }
    #[test]
    fn small_u64_lut_public_wire_and_negative_sign_match_fallback() {
        for n in [1024_usize, 1025, 1087, 1088, 8193, 32769] {
            for pattern in 0..8 {
                let mut state = 0x9e37_79b9_7f4a_7c15u64;
                let values: Vec<u64> = (0..n)
                    .map(|i| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        if i < 8 {
                            return state & 31;
                        }
                        match pattern {
                            0 => {
                                if i + 1 == n {
                                    u64::MAX
                                } else {
                                    0
                                }
                            }
                            1 => {
                                if i % 17 == 0 {
                                    state
                                } else {
                                    state & 31
                                }
                            }
                            2 => {
                                if i % 2 == 0 {
                                    state
                                } else {
                                    state & 31
                                }
                            }
                            3 => state,
                            5 => {
                                if i % 17 == 0 {
                                    state
                                } else {
                                    7
                                }
                            }
                            6 => {
                                if i % 19 == 0 {
                                    state & 31
                                } else if i + 1 == n {
                                    u64::MAX
                                } else {
                                    31
                                }
                            }
                            7 => {
                                if i + 1 == n {
                                    u64::MAX
                                } else {
                                    16
                                }
                            }
                            _ => {
                                if i % 19 == 0 {
                                    1u64 << (i % 64)
                                } else {
                                    state & 31
                                }
                            }
                        }
                    })
                    .collect();
                check(&values, false);
                let mut signed: Vec<i64> = values
                    .iter()
                    .map(|&v| (v & i64::MAX as u64) as i64)
                    .collect();
                check(&signed, true);
                signed[n - 1] = -1;
                assert!(
                    encode_primitive_slice(&signed, true, Validity::AllValid, PivcoOptions::pha())
                        .is_err()
                );
                check(&signed, false);
            }
        }
    }
}

fn validate_int_encode_args(len: usize, validity: Validity<'_>, opts: PivcoOptions) -> Result<u8> {
    let block_shift = if opts.block_shift == 0 {
        DEFAULT_BLOCK_SHIFT
    } else {
        opts.block_shift
    };
    pivco_ensure!(
        (MIN_BLOCK_SHIFT..=MAX_BLOCK_SHIFT).contains(&block_shift),
        "Pivco block_shift {block_shift} must be in {MIN_BLOCK_SHIFT}..={MAX_BLOCK_SHIFT}"
    );
    if let Validity::Bitmask { bytes, bit_offset } = validity {
        let end_bit = bit_offset
            .checked_add(len)
            .ok_or_else(|| pivco_err!("Pivco validity bitmask offset + len overflow"))?;
        pivco_ensure!(
            end_bit.div_ceil(8) <= bytes.len(),
            "Pivco validity bitmask too short: need {} bytes, got {}",
            end_bit.div_ceil(8),
            bytes.len()
        );
    }
    Ok(block_shift)
}

fn negative_value_err<T: Copy + AsPrimitive<i64>>(slice: &[T]) -> crate::error::Error {
    let bad = slice
        .iter()
        .map(|&v| AsPrimitive::<i64>::as_(v))
        .find(|&s| s < 0)
        .unwrap_or(-1);
    pivco_err!("Pivco requires non-negative values; found {bad}")
}

fn empty_int_buffers(block_shift: u8, opts: PivcoOptions) -> EncodedPivcoBuffers {
    let counts = [0u64; MAX_SYMS];
    let tree = IntTree::new(build_tree(&counts, opts, 1usize << block_shift));
    EncodedPivcoBuffers {
        block_shift,
        last_block_len: 0,
        tree,
        features: FormatFeatures::NONE,
        block_headers: Vec::new(),
        tree_payload: Vec::new(),
        raw_bits: Vec::new(),
    }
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
    let block_shift = validate_int_encode_args(values.len(), validity, opts)?;
    if values.is_empty() {
        return Ok((empty_int_buffers(block_shift, opts), false));
    }

    if let Some(tree) = cached.as_ref()
        && let Some(fill_rank) = cached_tree_fill_rank(tree, values.len(), validity, opts)
        && let Some(bufs) = encode_blocks_with_tree::<true, T>(
            values,
            is_signed,
            validity,
            tree,
            fill_rank,
            None,
            opts,
            block_shift,
        )?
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
    let new_tree = IntTree::new(build_tree(&counts, opts, 1usize << block_shift));
    let bufs = encode_blocks_with_tree::<false, T>(
        values,
        is_signed,
        validity,
        &new_tree,
        new_tree.sym_to_rank[usize::from(fill_sym)],
        Some(&counts),
        opts,
        block_shift,
    )?
    .ok_or_else(|| pivco_err!("Pivco unchecked integer encode failed"))?;
    *cached = Some(new_tree);
    Ok((bufs, false))
}

fn cached_tree_fill_rank(
    tree: &IntTree,
    len: usize,
    validity: Validity<'_>,
    opts: PivcoOptions,
) -> Option<u8> {
    if tree
        .tree()
        .rank_to_sym()
        .iter()
        .any(|&s| usize::from(s) >= MAX_SYMS)
    {
        return None;
    }
    if opts.tree_mode == crate::tree::PivcoTreeMode::OrderPreserving
        && !tree.tree().is_order_preserving()
    {
        return None;
    }
    if !opts.allow_flat
        && tree
            .tree()
            .nodes
            .iter()
            .any(|n| matches!(n, crate::tree::PivcoNode::Flat { .. }))
    {
        return None;
    }
    if let Some(sym) = (0..32usize).find(|&s| tree.sym_to_rank[s] != 0xFF) {
        return Some(tree.sym_to_rank[sym]);
    }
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
    if has_nulls { None } else { Some(0) }
}

#[expect(clippy::too_many_arguments)]
fn encode_blocks_with_tree<const CHECKED: bool, T>(
    values: &[T],
    is_signed: bool,
    validity: Validity<'_>,
    tree: &IntTree,
    fill_rank: u8,
    counts: Option<&[u64; MAX_SYMS]>,
    opts: PivcoOptions,
    block_shift: u8,
) -> Result<Option<EncodedPivcoBuffers>>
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
    let (est_tree_bytes, est_raw_words) = if let Some(c) = counts {
        let lens = tree.tree().code_lens();
        let coded_bits: u64 = c.iter().zip(lens).map(|(&cnt, l)| cnt * u64::from(l)).sum();
        let raw_words = if has_extra_bits {
            let raw_bits: u64 = c[..MAX_SYMS]
                .iter()
                .enumerate()
                .map(|(s, &cnt)| cnt.saturating_mul(u64::from(RAW_WIDTHS[s])))
                .sum();
            if raw_bits > 0 {
                usize::try_from(raw_bits.div_ceil(64))
                    .unwrap_or(0)
                    .saturating_add(num_blocks)
            } else {
                0
            }
        } else {
            0
        };
        (
            (coded_bits.div_ceil(8) as usize) + num_blocks * 16,
            raw_words,
        )
    } else {
        (len, 0)
    };
    let mut tree_payload_buf = Vec::with_capacity(est_tree_bytes);
    let mut bit_writer = BitWriter::with_capacity(est_raw_words);
    let mut scratch = EncodeScratch::new(block_values);
    let max_raw_bits = RAW_WIDTHS[usize::from(tree.tree().max_sym)];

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

        let ok = populate_cached_block_ranks::<CHECKED, T>(
            slice,
            block_start,
            is_signed,
            has_extra_bits,
            max_raw_bits,
            fill_rank,
            validity,
            &tree.sym_to_rank,
            &mut scratch.ranks_root[..block_len],
            &mut bit_writer,
        )?;
        if CHECKED && !ok {
            return Ok(None);
        }
        debug_assert!(tree_payload_buf.len().is_multiple_of(4));
        encode_block_ranks(
            false,
            tree.tree(),
            &mut scratch.ranks_root[..block_len + PARTITION_SLACK],
            block_len,
            opts.pha_enabled,
            &mut scratch.bm_scratch,
            &mut scratch.rans_words,
            &mut scratch.part_arena,
            &mut scratch.hdr_buf,
            &mut tree_payload_buf,
        )?;
        debug_assert!(tree_payload_buf.len().is_multiple_of(4));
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

    let raw_bits = if bit_writer.words.is_empty() {
        Vec::new()
    } else {
        bit_writer.words
    };
    Ok(Some(EncodedPivcoBuffers {
        block_shift,
        last_block_len,
        tree: tree.clone(),
        features: FormatFeatures::NONE,
        block_headers: headers_buf,
        tree_payload: tree_payload_buf,
        raw_bits,
    }))
}

#[expect(clippy::too_many_arguments)]
fn populate_cached_block_ranks<const CHECKED: bool, T>(
    slice: &[T],
    block_start: usize,
    is_signed: bool,
    has_extra_bits: bool,
    max_raw_bits: u8,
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
                return bit_writer.write_block_all_valid::<CHECKED, T>(
                    slice,
                    is_signed,
                    max_raw_bits,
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
                    if CHECKED {
                        neg_or |= s;
                    }
                    s as u64
                } else {
                    v.as_()
                };
                if CHECKED {
                    overflow_or |= u;
                    let rank = sym_to_rank[(u as usize) & 31];
                    max_rank = max_rank.max(rank);
                    *dst = rank;
                } else {
                    *dst = sym_to_rank[usize::from(u as u8)];
                }
            }
            if CHECKED {
                if is_signed && neg_or < 0 {
                    return Err(negative_value_err(slice));
                }
                if overflow_or >= 32 || max_rank == 0xFF {
                    return Ok(false);
                }
            }
        }
        Validity::Bitmask { bytes, bit_offset } => {
            ranks_out.fill(fill_rank);
            let mut missing = false;
            for_each_set_run(bytes, bit_offset + block_start, slice.len(), |rs, re| {
                for (dst, &v) in ranks_out[rs..re].iter_mut().zip(&slice[rs..re]) {
                    let u = if is_signed {
                        let s: i64 = v.as_();
                        if CHECKED {
                            pivco_ensure!(s >= 0, "Pivco requires non-negative values; found {s}");
                        }
                        s as u64
                    } else {
                        v.as_()
                    };
                    if CHECKED && !has_extra_bits && u >= 32 {
                        missing = true;
                        return Ok(());
                    }
                    let (sym, ebits, raw) = encode_pow2_bin(u);
                    let rank = sym_to_rank[usize::from(sym)];
                    if CHECKED && rank == 0xFF {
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
            if CHECKED && missing {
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
