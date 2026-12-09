// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! DP-learned variable-width binning (`BinTable`) + 4-way interleaved remainder packing on top of
//! [`EncodedBytes`] (`PHA` / auto-promoted `OP-PHA`).
//!
//! Generalizes [`Pow2-Bin`](crate::pow2_sym_and_ebits) to arbitrary sorted distributions
//! (`u64`, `i64`, `f64`, `f32`) with zero patches and 8,192-row independently decodable blocks.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_ptr_alignment,
    clippy::cast_sign_loss,
    clippy::items_after_statements,
    clippy::many_single_char_names,
    clippy::map_unwrap_or,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::unreadable_literal
)]

use alloc::vec;
use alloc::vec::Vec;

use crate::ByteDecoder;
use crate::ByteOptions;
use crate::EncodedBytes;
use crate::Error;
use crate::estimate_byte_compressed_bits;

/// Default rows per independently decodable block (`8,192`).
pub const DEFAULT_BINNED_BLOCK_SIZE: usize = 8192;

/// Maximum DP-learned bins before contiguous gap insertion (`<= 256` total bins after gaps).
const MAX_DP_BINS: usize = 120;

/// Maximum `bpv` penalty allowed when auto-promoting default `PHA` to `OP-PHA`.
const OP_PHA_PROMOTE_MAX_PENALTY_BPV: f64 = 0.02;

/// Sorted, contiguous variable-width bin table (`1..=256` entries).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinTable {
    /// Strictly increasing bin lower bounds in ordered-`u64` space.
    pub lowers: Vec<u64>,
    /// Per-bin extra bit widths (`0..=64`), same length as `lowers`.
    pub ebits: Vec<u8>,
}

impl BinTable {
    /// Maximum extra bit width across all bins.
    #[inline]
    pub fn max_ebits(&self) -> u8 {
        self.ebits.iter().copied().max().unwrap_or(0)
    }

    /// Builds 256-entry L1-resident `(lowers, ebits, masks)` lookup tables for branchless decode.
    pub fn build_luts(&self) -> ([u64; 256], [u8; 256], [u64; 256]) {
        let mut lo = [0u64; 256];
        let mut eb = [0u8; 256];
        let mut mask = [0u64; 256];
        for (i, (&l, &e)) in self.lowers.iter().zip(self.ebits.iter()).enumerate() {
            lo[i] = l;
            eb[i] = e;
            mask[i] = if e == 64 { u64::MAX } else { (1u64 << e) - 1 };
        }
        (lo, eb, mask)
    }
}

// ---------------------------------------------------------------------------
// Order-preserving float <-> u64 bijections with optional FloatQuant shift
// ---------------------------------------------------------------------------

#[inline]
pub fn f64_to_ordered_tz0(x: f64) -> u64 {
    let b = x.to_bits();
    let mask = ((b as i64) >> 63) as u64 | (1u64 << 63);
    b ^ mask
}

#[inline]
pub fn ordered_to_f64_tz0(u: u64) -> f64 {
    let mask = (((u ^ (1u64 << 63)) as i64) >> 63) as u64 | (1u64 << 63);
    f64::from_bits(u ^ mask)
}

#[inline]
pub fn f64_to_ordered_quant(x: f64, tz: u8, width_mask: u64, top_bit: u64) -> u64 {
    let b = x.to_bits();
    let shifted = b >> tz;
    let mask = if (b as i64) < 0 { width_mask } else { top_bit };
    shifted ^ mask
}

#[inline]
pub fn ordered_quant_to_f64(q: u64, tz: u8, width_mask: u64, top_bit: u64) -> f64 {
    let mask = if (q & top_bit) == 0 {
        width_mask
    } else {
        top_bit
    };
    f64::from_bits((q ^ mask) << tz)
}

// ---------------------------------------------------------------------------
// Specialized branchless binary search (`8 / 16 / 32 / 64 / 128 / 256` bins)
// ---------------------------------------------------------------------------

#[inline]
fn find_bin_8(lowers: &[u64; 8], last_bin: usize, u: u64) -> usize {
    let mut idx = 0usize;
    if lowers[idx + 4] <= u {
        idx += 4;
    }
    if lowers[idx + 2] <= u {
        idx += 2;
    }
    if lowers[idx + 1] <= u {
        idx += 1;
    }
    idx.min(last_bin)
}

#[inline]
fn find_bin_16(lowers: &[u64; 16], last_bin: usize, u: u64) -> usize {
    let mut idx = 0usize;
    if lowers[idx + 8] <= u {
        idx += 8;
    }
    if lowers[idx + 4] <= u {
        idx += 4;
    }
    if lowers[idx + 2] <= u {
        idx += 2;
    }
    if lowers[idx + 1] <= u {
        idx += 1;
    }
    idx.min(last_bin)
}

#[inline]
fn find_bin_32(lowers: &[u64; 32], last_bin: usize, u: u64) -> usize {
    let mut idx = 0usize;
    if lowers[idx + 16] <= u {
        idx += 16;
    }
    if lowers[idx + 8] <= u {
        idx += 8;
    }
    if lowers[idx + 4] <= u {
        idx += 4;
    }
    if lowers[idx + 2] <= u {
        idx += 2;
    }
    if lowers[idx + 1] <= u {
        idx += 1;
    }
    idx.min(last_bin)
}

#[inline]
fn find_bin_64(lowers: &[u64; 64], last_bin: usize, u: u64) -> usize {
    let mut idx = 0usize;
    if lowers[idx + 32] <= u {
        idx += 32;
    }
    if lowers[idx + 16] <= u {
        idx += 16;
    }
    if lowers[idx + 8] <= u {
        idx += 8;
    }
    if lowers[idx + 4] <= u {
        idx += 4;
    }
    if lowers[idx + 2] <= u {
        idx += 2;
    }
    if lowers[idx + 1] <= u {
        idx += 1;
    }
    idx.min(last_bin)
}

#[inline]
fn find_bin_128(lowers: &[u64; 128], last_bin: usize, u: u64) -> usize {
    let mut idx = 0usize;
    if lowers[idx + 64] <= u {
        idx += 64;
    }
    if lowers[idx + 32] <= u {
        idx += 32;
    }
    if lowers[idx + 16] <= u {
        idx += 16;
    }
    if lowers[idx + 8] <= u {
        idx += 8;
    }
    if lowers[idx + 4] <= u {
        idx += 4;
    }
    if lowers[idx + 2] <= u {
        idx += 2;
    }
    if lowers[idx + 1] <= u {
        idx += 1;
    }
    idx.min(last_bin)
}

#[inline]
fn find_bin_256(lowers: &[u64; 256], last_bin: usize, u: u64) -> usize {
    let mut idx = 0usize;
    if lowers[idx + 128] <= u {
        idx += 128;
    }
    if lowers[idx + 64] <= u {
        idx += 64;
    }
    if lowers[idx + 32] <= u {
        idx += 32;
    }
    if lowers[idx + 16] <= u {
        idx += 16;
    }
    if lowers[idx + 8] <= u {
        idx += 8;
    }
    if lowers[idx + 4] <= u {
        idx += 4;
    }
    if lowers[idx + 2] <= u {
        idx += 2;
    }
    if lowers[idx + 1] <= u {
        idx += 1;
    }
    idx.min(last_bin)
}

// ---------------------------------------------------------------------------
// Sampled O(M^2 * K) DP bin learner with heavy-hitter isolation & zero patches
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct ElemInterval {
    min: u64,
    max: u64,
    count: u64,
}

#[inline]
fn log2_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.log2()
    }
    #[cfg(not(feature = "std"))]
    {
        // Fast IEEE-754 exponent + mantissa approximation for no_std DP scoring.
        let bits = x.to_bits();
        let exp = ((bits >> 52) & 0x7ff) as i64 - 1023;
        let frac = ((bits & 0x000f_ffff_ffff_ffff) as f64) / ((1u64 << 52) as f64);
        (exp as f64) + frac
    }
}

/// Learns `<= 256` sorted, contiguous bins covering `[global_min, global_max]` with zero patches.
pub fn learn_bins_dp(
    sample: &mut [u64],
    total_valid: usize,
    global_min: u64,
    global_max: u64,
) -> BinTable {
    if global_min >= global_max {
        return BinTable {
            lowers: vec![global_min],
            ebits: vec![0],
        };
    }
    if sample.is_empty() {
        let span = global_max - global_min;
        let eb = (64 - span.leading_zeros()) as u8;
        return BinTable {
            lowers: vec![global_min],
            ebits: vec![eb],
        };
    }
    sample.sort_unstable();
    let sn = sample.len();

    let mut splitters: Vec<u64> = Vec::with_capacity(256);
    const QUANTILE_SPLITS: usize = 160;
    for k in 1..QUANTILE_SPLITS {
        splitters.push(sample[k * sn / QUANTILE_SPLITS]);
    }
    let hh_thresh = (sn / 300).max(2);
    let mut idx = 0;
    while idx < sn {
        let v = sample[idx];
        let mut end = idx + 1;
        while end < sn && sample[end] == v {
            end += 1;
        }
        if end - idx >= hh_thresh {
            splitters.push(v);
            if let Some(next_v) = v.checked_add(1) {
                splitters.push(next_v);
            }
        }
        idx = end;
    }
    splitters.sort_unstable();
    splitters.dedup();
    if splitters.len() > 220 {
        let stride_s = splitters.len() as f64 / 220.0;
        splitters = (0..220)
            .map(|k| splitters[(k as f64 * stride_s) as usize])
            .collect();
        splitters.dedup();
    }

    let mut intervals: Vec<ElemInterval> = Vec::with_capacity(splitters.len() + 1);
    let mut s_idx = 0usize;
    let mut sp_idx = 0usize;
    while s_idx < sn {
        while sp_idx < splitters.len() && splitters[sp_idx] <= sample[s_idx] {
            sp_idx += 1;
        }
        let limit = if sp_idx < splitters.len() {
            splitters[sp_idx]
        } else {
            u64::MAX
        };
        let start = s_idx;
        let lo = sample[start];
        while s_idx < sn && (sp_idx == splitters.len() || sample[s_idx] < limit) {
            s_idx += 1;
        }
        intervals.push(ElemInterval {
            min: lo,
            max: sample[s_idx - 1],
            count: (s_idx - start) as u64,
        });
    }

    let m = intervals.len();
    let k_max = MAX_DP_BINS.min(m);
    let scale = (total_valid.max(1) as f64) / (sn as f64);
    let mut pref = vec![0u64; m + 1];
    for i in 0..m {
        pref[i + 1] = pref[i] + intervals[i].count;
    }
    let log2_sn = log2_f64(sn as f64);
    const BIN_META_BITS: f64 = 80.0;

    let bin_cost = |l: usize, r: usize| -> f64 {
        let c = pref[r] - pref[l];
        let span = intervals[r - 1].max - intervals[l].min;
        let ebits = if span == 0 {
            0u32
        } else {
            64 - span.leading_zeros()
        };
        let c_f = c as f64;
        (c_f * scale) * (log2_sn - log2_f64(c_f) + ebits as f64) + BIN_META_BITS
    };

    let mut prev = vec![f64::INFINITY; m + 1];
    let mut curr = vec![f64::INFINITY; m + 1];
    let mut parent = vec![vec![0u16; m + 1]; k_max + 1];
    for j in 1..=m {
        prev[j] = bin_cost(0, j);
    }
    let mut best_k = 1usize;
    let mut best_cost = prev[m];
    for k in 2..=k_max {
        curr.fill(f64::INFINITY);
        for j in k..=m {
            let mut best = f64::INFINITY;
            let mut best_i = k - 1;
            for l in (k - 1)..j {
                let c = prev[l] + bin_cost(l, j);
                if c < best {
                    best = c;
                    best_i = l;
                }
            }
            curr[j] = best;
            parent[k][j] = best_i as u16;
        }
        if curr[m] < best_cost {
            best_cost = curr[m];
            best_k = k;
        }
        core::mem::swap(&mut prev, &mut curr);
        if k >= best_k + 4 {
            break;
        }
    }

    let mut dp_ranges = Vec::with_capacity(best_k);
    let mut j = m;
    for k in (1..=best_k).rev() {
        let l = parent[k][j] as usize;
        dp_ranges.push((intervals[l].min, intervals[j - 1].max));
        j = l;
    }
    dp_ranges.reverse();

    let mut lowers = Vec::with_capacity(dp_ranges.len() * 2 + 2);
    let mut ebits = Vec::with_capacity(dp_ranges.len() * 2 + 2);
    let mut push = |lo: u64, hi: u64| {
        let span = hi - lo;
        let eb = if span == 0 {
            0
        } else {
            (64 - span.leading_zeros()) as u8
        };
        lowers.push(lo);
        ebits.push(eb);
    };
    if global_min < dp_ranges[0].0 {
        push(global_min, dp_ranges[0].0 - 1);
    }
    for (idx, &(lo, hi)) in dp_ranges.iter().enumerate() {
        push(lo, hi);
        if idx + 1 < dp_ranges.len() {
            let next_lo = dp_ranges[idx + 1].0;
            if let Some(gap_lo) = hi.checked_add(1)
                && gap_lo < next_lo
            {
                push(gap_lo, next_lo - 1);
            }
        }
    }
    if let Some(&(_, last_hi)) = dp_ranges.last()
        && last_hi < global_max
    {
        push(last_hi + 1, global_max);
    }
    BinTable { lowers, ebits }
}

// ---------------------------------------------------------------------------
// 4-way interleaved branchless packing & unpacking
// ---------------------------------------------------------------------------

#[inline]
unsafe fn write_bits_u64(ptr: *mut u8, bit_off: usize, delta: u64) {
    // SAFETY: Caller guarantees `ptr` has >= 16 bytes slack past `bit_off >> 3`.
    unsafe {
        let p = ptr.add(bit_off >> 3).cast::<u64>();
        p.write_unaligned(p.read_unaligned() | (delta << (bit_off & 7)));
    }
}

#[inline]
unsafe fn write_bits_u128(ptr: *mut u8, bit_off: usize, delta: u64) {
    // SAFETY: Caller guarantees `ptr` has >= 16 bytes slack past `bit_off >> 3`.
    unsafe {
        let p = ptr.add(bit_off >> 3).cast::<u128>();
        p.write_unaligned(p.read_unaligned() | ((delta as u128) << (bit_off & 7)));
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn pack_block_4way(
    block_vals: &[u64],
    block_syms: &mut [u8],
    lowers_256: &[u64; 256],
    ebits_256: &[u8; 256],
    num_bins: usize,
    max_ebits: u8,
    p0: *mut u8,
    p1: *mut u8,
    p2: *mut u8,
    p3: *mut u8,
) -> [usize; 4] {
    let blen = block_vals.len();
    let quads = blen / 4;
    let last_bin = num_bins - 1;
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (0usize, 0usize, 0usize, 0usize);

    macro_rules! pack_loop_u64 {
        ($n:expr, $find:ident) => {{
            let mut l = [u64::MAX; $n];
            l.copy_from_slice(&lowers_256[..$n]);
            for q in 0..quads {
                let base = q * 4;
                let (u0, u1, u2, u3) = (
                    block_vals[base],
                    block_vals[base + 1],
                    block_vals[base + 2],
                    block_vals[base + 3],
                );
                let i0 = $find(&l, last_bin, u0);
                let i1 = $find(&l, last_bin, u1);
                let i2 = $find(&l, last_bin, u2);
                let i3 = $find(&l, last_bin, u3);
                block_syms[base] = i0 as u8;
                block_syms[base + 1] = i1 as u8;
                block_syms[base + 2] = i2 as u8;
                block_syms[base + 3] = i3 as u8;
                // SAFETY: `p0..p3` have >= 16B slack past max written bit.
                unsafe {
                    write_bits_u64(p0, bo0, u0.wrapping_sub(l[i0]));
                    write_bits_u64(p1, bo1, u1.wrapping_sub(l[i1]));
                    write_bits_u64(p2, bo2, u2.wrapping_sub(l[i2]));
                    write_bits_u64(p3, bo3, u3.wrapping_sub(l[i3]));
                }
                bo0 += usize::from(ebits_256[i0]);
                bo1 += usize::from(ebits_256[i1]);
                bo2 += usize::from(ebits_256[i2]);
                bo3 += usize::from(ebits_256[i3]);
            }
            for i in (quads * 4)..blen {
                let u = block_vals[i];
                let idx = $find(&l, last_bin, u);
                block_syms[i] = idx as u8;
                // SAFETY: `p0` has >= 16B slack.
                unsafe { write_bits_u64(p0, bo0, u.wrapping_sub(l[idx])) };
                bo0 += usize::from(ebits_256[idx]);
            }
        }};
    }

    if max_ebits <= 56 {
        if num_bins <= 8 {
            pack_loop_u64!(8, find_bin_8);
        } else if num_bins <= 16 {
            pack_loop_u64!(16, find_bin_16);
        } else if num_bins <= 32 {
            pack_loop_u64!(32, find_bin_32);
        } else if num_bins <= 64 {
            pack_loop_u64!(64, find_bin_64);
        } else if num_bins <= 128 {
            pack_loop_u64!(128, find_bin_128);
        } else {
            pack_loop_u64!(256, find_bin_256);
        }
    } else {
        for q in 0..quads {
            let base = q * 4;
            let (u0, u1, u2, u3) = (
                block_vals[base],
                block_vals[base + 1],
                block_vals[base + 2],
                block_vals[base + 3],
            );
            let i0 = find_bin_256(lowers_256, last_bin, u0);
            let i1 = find_bin_256(lowers_256, last_bin, u1);
            let i2 = find_bin_256(lowers_256, last_bin, u2);
            let i3 = find_bin_256(lowers_256, last_bin, u3);
            block_syms[base] = i0 as u8;
            block_syms[base + 1] = i1 as u8;
            block_syms[base + 2] = i2 as u8;
            block_syms[base + 3] = i3 as u8;
            // SAFETY: `p0..p3` have >= 16B slack.
            unsafe {
                write_bits_u128(p0, bo0, u0.wrapping_sub(lowers_256[i0]));
                write_bits_u128(p1, bo1, u1.wrapping_sub(lowers_256[i1]));
                write_bits_u128(p2, bo2, u2.wrapping_sub(lowers_256[i2]));
                write_bits_u128(p3, bo3, u3.wrapping_sub(lowers_256[i3]));
            }
            bo0 += usize::from(ebits_256[i0]);
            bo1 += usize::from(ebits_256[i1]);
            bo2 += usize::from(ebits_256[i2]);
            bo3 += usize::from(ebits_256[i3]);
        }
        for i in (quads * 4)..blen {
            let u = block_vals[i];
            let idx = find_bin_256(lowers_256, last_bin, u);
            block_syms[i] = idx as u8;
            // SAFETY: `p0` has >= 16B slack.
            unsafe { write_bits_u128(p0, bo0, u.wrapping_sub(lowers_256[idx])) };
            bo0 += usize::from(ebits_256[idx]);
        }
    }
    [bo0, bo1, bo2, bo3]
}

/// Zero-heap-copy block-streaming 4-way packer into `(syms, raw_lane_offsets, raw_bits)`.
pub fn pack_4way_streaming(
    n: usize,
    table: &BinTable,
    block_size: usize,
    mut fill_block: impl FnMut(usize, &mut [u64]),
) -> (Vec<u8>, Vec<u32>, Vec<u8>) {
    let num_bins = table.lowers.len();
    let mut lowers_256 = [u64::MAX; 256];
    let mut ebits_256 = [0u8; 256];
    let mut max_ebits = 0u8;
    for i in 0..num_bins {
        lowers_256[i] = table.lowers[i];
        ebits_256[i] = table.ebits[i];
        max_ebits = max_ebits.max(table.ebits[i]);
    }

    let mut syms = vec![0u8; n];
    let mut block_buf = vec![0u64; block_size.min(n)];
    if max_ebits == 0 {
        let last_bin = num_bins - 1;
        for (b_idx, block_syms) in syms.chunks_mut(block_size).enumerate() {
            let blen = block_syms.len();
            fill_block(b_idx * block_size, &mut block_buf[..blen]);
            for (dst, &u) in block_syms.iter_mut().zip(&block_buf[..blen]) {
                *dst = find_bin_256(&lowers_256, last_bin, u) as u8;
            }
        }
        return (syms, Vec::new(), Vec::new());
    }

    let num_blocks = n.div_ceil(block_size);
    let lane_cap = block_size.div_ceil(4);
    let lane_max_bytes = (lane_cap * usize::from(max_ebits)).div_ceil(8) + 16;
    let mut l0 = vec![0u8; lane_max_bytes];
    let mut l1 = vec![0u8; lane_max_bytes];
    let mut l2 = vec![0u8; lane_max_bytes];
    let mut l3 = vec![0u8; lane_max_bytes];
    let mut prev_b = [lane_max_bytes; 4];

    let mut raw_lane_offsets = Vec::with_capacity(num_blocks * 4 + 1);
    let mut raw_bits =
        Vec::with_capacity((n * usize::from(max_ebits)).div_ceil(8) + num_blocks * 4 + 16);

    for (b_idx, block_syms) in syms.chunks_mut(block_size).enumerate() {
        let blen = block_syms.len();
        fill_block(b_idx * block_size, &mut block_buf[..blen]);
        l0[..prev_b[0].min(lane_max_bytes)].fill(0);
        l1[..prev_b[1].min(lane_max_bytes)].fill(0);
        l2[..prev_b[2].min(lane_max_bytes)].fill(0);
        l3[..prev_b[3].min(lane_max_bytes)].fill(0);
        let [bo0, bo1, bo2, bo3] = pack_block_4way(
            &block_buf[..blen],
            block_syms,
            &lowers_256,
            &ebits_256,
            num_bins,
            max_ebits,
            l0.as_mut_ptr(),
            l1.as_mut_ptr(),
            l2.as_mut_ptr(),
            l3.as_mut_ptr(),
        );

        let b0 = bo0.div_ceil(8);
        let b1 = bo1.div_ceil(8);
        let b2 = bo2.div_ceil(8);
        let b3 = bo3.div_ceil(8);
        prev_b = [b0 + 16, b1 + 16, b2 + 16, b3 + 16];

        let o0 = raw_bits.len() as u32;
        raw_bits.extend_from_slice(&l0[..b0]);
        let o1 = raw_bits.len() as u32;
        raw_bits.extend_from_slice(&l1[..b1]);
        let o2 = raw_bits.len() as u32;
        raw_bits.extend_from_slice(&l2[..b2]);
        let o3 = raw_bits.len() as u32;
        raw_bits.extend_from_slice(&l3[..b3]);

        raw_lane_offsets.extend_from_slice(&[o0, o1, o2, o3]);
    }
    raw_lane_offsets.push(raw_bits.len() as u32);
    raw_bits.resize(raw_bits.len() + 16, 0);
    (syms, raw_lane_offsets, raw_bits)
}

/// Branchless 4-way interleaved block unpack into ordered `u64` values.
#[allow(clippy::too_many_arguments)]
pub fn unpack_block_4way_u64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    lo_lut: &[u64; 256],
    eb_lut: &[u8; 256],
    mask_lut: &[u64; 256],
    max_ebits: u8,
    dst: &mut [u64],
) {
    let blen = syms.len();
    debug_assert_eq!(dst.len(), blen);
    if max_ebits == 0 {
        for (d, &s) in dst.iter_mut().zip(syms.iter()) {
            *d = lo_lut[usize::from(s)];
        }
        return;
    }
    let raw_ptr = raw_bits.as_ptr();
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    );
    let quads = blen / 4;
    if max_ebits <= 57 {
        // SAFETY: `raw_bits` has >= 16B trailing slack.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let s0 = usize::from(*syms.get_unchecked(base));
                let s1 = usize::from(*syms.get_unchecked(base + 1));
                let s2 = usize::from(*syms.get_unchecked(base + 2));
                let s3 = usize::from(*syms.get_unchecked(base + 3));
                let w0 = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let w1 = raw_ptr.add(bo1 >> 3).cast::<u64>().read_unaligned();
                let w2 = raw_ptr.add(bo2 >> 3).cast::<u64>().read_unaligned();
                let w3 = raw_ptr.add(bo3 >> 3).cast::<u64>().read_unaligned();
                *dst.get_unchecked_mut(base) = lo_lut
                    .get_unchecked(s0)
                    .wrapping_add((w0 >> (bo0 & 7)) & *mask_lut.get_unchecked(s0));
                *dst.get_unchecked_mut(base + 1) = lo_lut
                    .get_unchecked(s1)
                    .wrapping_add((w1 >> (bo1 & 7)) & *mask_lut.get_unchecked(s1));
                *dst.get_unchecked_mut(base + 2) = lo_lut
                    .get_unchecked(s2)
                    .wrapping_add((w2 >> (bo2 & 7)) & *mask_lut.get_unchecked(s2));
                *dst.get_unchecked_mut(base + 3) = lo_lut
                    .get_unchecked(s3)
                    .wrapping_add((w3 >> (bo3 & 7)) & *mask_lut.get_unchecked(s3));
                bo0 += usize::from(*eb_lut.get_unchecked(s0));
                bo1 += usize::from(*eb_lut.get_unchecked(s1));
                bo2 += usize::from(*eb_lut.get_unchecked(s2));
                bo3 += usize::from(*eb_lut.get_unchecked(s3));
            }
            for i in (quads * 4)..blen {
                let s = usize::from(*syms.get_unchecked(i));
                let w = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                *dst.get_unchecked_mut(i) = lo_lut
                    .get_unchecked(s)
                    .wrapping_add((w >> (bo0 & 7)) & *mask_lut.get_unchecked(s));
                bo0 += usize::from(*eb_lut.get_unchecked(s));
            }
        }
    } else {
        // SAFETY: `raw_bits` has >= 16B trailing slack.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let s0 = usize::from(*syms.get_unchecked(base));
                let s1 = usize::from(*syms.get_unchecked(base + 1));
                let s2 = usize::from(*syms.get_unchecked(base + 2));
                let s3 = usize::from(*syms.get_unchecked(base + 3));
                let w0 = raw_ptr.add(bo0 >> 3).cast::<u128>().read_unaligned();
                let w1 = raw_ptr.add(bo1 >> 3).cast::<u128>().read_unaligned();
                let w2 = raw_ptr.add(bo2 >> 3).cast::<u128>().read_unaligned();
                let w3 = raw_ptr.add(bo3 >> 3).cast::<u128>().read_unaligned();
                *dst.get_unchecked_mut(base) = lo_lut
                    .get_unchecked(s0)
                    .wrapping_add(((w0 >> (bo0 & 7)) as u64) & *mask_lut.get_unchecked(s0));
                *dst.get_unchecked_mut(base + 1) = lo_lut
                    .get_unchecked(s1)
                    .wrapping_add(((w1 >> (bo1 & 7)) as u64) & *mask_lut.get_unchecked(s1));
                *dst.get_unchecked_mut(base + 2) = lo_lut
                    .get_unchecked(s2)
                    .wrapping_add(((w2 >> (bo2 & 7)) as u64) & *mask_lut.get_unchecked(s2));
                *dst.get_unchecked_mut(base + 3) = lo_lut
                    .get_unchecked(s3)
                    .wrapping_add(((w3 >> (bo3 & 7)) as u64) & *mask_lut.get_unchecked(s3));
                bo0 += usize::from(*eb_lut.get_unchecked(s0));
                bo1 += usize::from(*eb_lut.get_unchecked(s1));
                bo2 += usize::from(*eb_lut.get_unchecked(s2));
                bo3 += usize::from(*eb_lut.get_unchecked(s3));
            }
            for i in (quads * 4)..blen {
                let s = usize::from(*syms.get_unchecked(i));
                let w = raw_ptr.add(bo0 >> 3).cast::<u128>().read_unaligned();
                *dst.get_unchecked_mut(i) = lo_lut
                    .get_unchecked(s)
                    .wrapping_add(((w >> (bo0 & 7)) as u64) & *mask_lut.get_unchecked(s));
                bo0 += usize::from(*eb_lut.get_unchecked(s));
            }
        }
    }
}

/// Auto-selects `OP-PHA` when within `0.02 bpv` of `PHA`, otherwise `PHA`.
pub fn choose_auto_byte_options(syms: &[u8], block_size: usize) -> ByteOptions {
    let n = syms.len();
    if n == 0 {
        return ByteOptions::op_pha().with_block_size(block_size);
    }
    let mut counts = [0u64; 256];
    let step = (n / 16_384).max(1);
    let mut sn = 0usize;
    let mut i = 0usize;
    while i < n {
        counts[usize::from(syms[i])] += 1;
        sn += 1;
        i += step;
    }
    let pha_opts = ByteOptions::pha().with_block_size(block_size);
    let op_opts = ByteOptions::op_pha().with_block_size(block_size);
    let pha_bits = estimate_byte_compressed_bits(&counts, sn, block_size, pha_opts)
        .map(|(b, _)| b)
        .unwrap_or(usize::MAX);
    let op_bits = estimate_byte_compressed_bits(&counts, sn, block_size, op_opts)
        .map(|(b, _)| b)
        .unwrap_or(usize::MAX);
    let penalty_bits = (OP_PHA_PROMOTE_MAX_PENALTY_BPV * (sn as f64)) as usize;
    if op_bits <= pha_bits.saturating_add(penalty_bits) {
        op_opts
    } else {
        pha_opts
    }
}

/// Self-contained DP-learned binned representation over [`EncodedBytes`].
#[derive(Clone, Debug)]
pub struct BinnedEncoded {
    pub table: BinTable,
    pub tz: u8,
    pub block_size: usize,
    pub bin_ids: EncodedBytes,
    pub raw_lane_offsets: Vec<u32>,
    pub raw_bits: Vec<u8>,
}

impl BinnedEncoded {
    /// Encodes a `u64` slice with DP-learned bins + 4-way interleaved `raw_bits`.
    pub fn encode_u64(vals: &[u64], opts: Option<ByteOptions>) -> Result<Self, Error> {
        let block_size = opts
            .map(|o| o.block_size)
            .filter(|&bs| bs > 0)
            .unwrap_or(DEFAULT_BINNED_BLOCK_SIZE);
        let n = vals.len();
        if n == 0 {
            let table = BinTable {
                lowers: vec![0],
                ebits: vec![0],
            };
            let bin_ids = EncodedBytes::encode(&[], opts.unwrap_or_else(ByteOptions::op_pha))?;
            return Ok(Self {
                table,
                tz: 0,
                block_size,
                bin_ids,
                raw_lane_offsets: Vec::new(),
                raw_bits: Vec::new(),
            });
        }
        let mut mn = u64::MAX;
        let mut mx = 0u64;
        for &v in vals {
            mn = mn.min(v);
            mx = mx.max(v);
        }
        let sample_cap = 16_384usize.min(n);
        let step = (n / sample_cap).max(1);
        let mut sample = Vec::with_capacity(sample_cap + 1);
        let mut i = 0;
        while i < n {
            sample.push(vals[i]);
            i += step;
        }
        let table = learn_bins_dp(&mut sample, n, mn, mx);
        let (syms, raw_lane_offsets, raw_bits) =
            pack_4way_streaming(n, &table, block_size, |start, dst| {
                dst.copy_from_slice(&vals[start..start + dst.len()]);
            });
        let byte_opts = opts
            .map(|o| {
                if o.block_size > 0 {
                    o
                } else {
                    o.with_block_size(block_size)
                }
            })
            .unwrap_or_else(|| choose_auto_byte_options(&syms, block_size));
        let bin_ids = EncodedBytes::encode(&syms, byte_opts)?;
        Ok(Self {
            table,
            tz: 0,
            block_size,
            bin_ids,
            raw_lane_offsets,
            raw_bits,
        })
    }

    /// Encodes an `f64` slice via order-preserving `FloatQuant` + DP-learned bins.
    pub fn encode_f64(vals: &[f64], opts: Option<ByteOptions>) -> Result<Self, Error> {
        let block_size = opts
            .map(|o| o.block_size)
            .filter(|&bs| bs > 0)
            .unwrap_or(DEFAULT_BINNED_BLOCK_SIZE);
        let n = vals.len();
        if n == 0 {
            return Self::encode_u64(&[], opts);
        }
        let mut tz = 52u32;
        for &x in vals {
            let b = x.to_bits();
            if b != 0 && b != (1u64 << 63) {
                tz = tz.min(b.trailing_zeros());
                if tz == 0 {
                    break;
                }
            }
        }
        let tz = tz as u8;
        let wm = u64::MAX >> tz;
        let tb = 1u64 << (63 - tz);
        let mut mn = u64::MAX;
        let mut mx = 0u64;
        for &x in vals {
            let q = if tz == 0 {
                f64_to_ordered_tz0(x)
            } else {
                f64_to_ordered_quant(x, tz, wm, tb)
            };
            mn = mn.min(q);
            mx = mx.max(q);
        }
        let sample_cap = 16_384usize.min(n);
        let step = (n / sample_cap).max(1);
        let mut sample = Vec::with_capacity(sample_cap + 1);
        let mut i = 0;
        while i < n {
            let q = if tz == 0 {
                f64_to_ordered_tz0(vals[i])
            } else {
                f64_to_ordered_quant(vals[i], tz, wm, tb)
            };
            sample.push(q);
            i += step;
        }
        let table = learn_bins_dp(&mut sample, n, mn, mx);
        let (syms, raw_lane_offsets, raw_bits) =
            pack_4way_streaming(n, &table, block_size, |start, dst| {
                let blen = dst.len();
                for (d, &x) in dst.iter_mut().zip(&vals[start..start + blen]) {
                    *d = if tz == 0 {
                        f64_to_ordered_tz0(x)
                    } else {
                        f64_to_ordered_quant(x, tz, wm, tb)
                    };
                }
            });
        let byte_opts = opts
            .map(|o| {
                if o.block_size > 0 {
                    o
                } else {
                    o.with_block_size(block_size)
                }
            })
            .unwrap_or_else(|| choose_auto_byte_options(&syms, block_size));
        let bin_ids = EncodedBytes::encode(&syms, byte_opts)?;
        Ok(Self {
            table,
            tz,
            block_size,
            bin_ids,
            raw_lane_offsets,
            raw_bits,
        })
    }

    /// Decodes a `u64` stream encoded with [`Self::encode_u64`].
    pub fn decode_u64(&self) -> Result<Vec<u64>, Error> {
        let len = self.bin_ids.len();
        let mut out = vec![0u64; len];
        if len == 0 {
            return Ok(out);
        }
        let (lo_lut, eb_lut, mask_lut) = self.table.build_luts();
        let max_ebits = self.table.max_ebits();
        let view = self.bin_ids.as_view();
        let mut decoder = ByteDecoder::for_tree(view.block_tree(0), self.block_size);
        let mut written = 0usize;
        for b in 0..view.num_blocks() {
            let blen = view.block_len(b);
            let syms = if view.block_is_raw(b) {
                view.block_payload(b)
            } else {
                decoder.decode_block_slice(view.block_tree(b), view.block_payload(b), blen)?
            };
            let offs = if max_ebits == 0 {
                [0; 4]
            } else {
                let base = b * 4;
                [
                    self.raw_lane_offsets[base] as usize,
                    self.raw_lane_offsets[base + 1] as usize,
                    self.raw_lane_offsets[base + 2] as usize,
                    self.raw_lane_offsets[base + 3] as usize,
                ]
            };
            unpack_block_4way_u64(
                syms,
                offs,
                &self.raw_bits,
                &lo_lut,
                &eb_lut,
                &mask_lut,
                max_ebits,
                &mut out[written..written + blen],
            );
            written += blen;
        }
        Ok(out)
    }

    /// Decodes an `f64` stream encoded with [`Self::encode_f64`].
    pub fn decode_f64(&self) -> Result<Vec<f64>, Error> {
        let ordered = self.decode_u64()?;
        let tz = self.tz;
        if tz == 0 {
            Ok(ordered.into_iter().map(ordered_to_f64_tz0).collect())
        } else {
            let wm = u64::MAX >> tz;
            let tb = 1u64 << (63 - tz);
            Ok(ordered
                .into_iter()
                .map(|q| ordered_quant_to_f64(q, tz, wm, tb))
                .collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_u64_with_extremes() {
        let vals: Vec<u64> = (0..20_000)
            .map(|i| match i % 5 {
                0 => 0,
                1 => u64::MAX,
                2 => 1_700_000_000_000 + (i as u64 % 4096),
                _ => 42_000,
            })
            .collect();
        let enc = BinnedEncoded::encode_u64(&vals, None).unwrap();
        let dec = enc.decode_u64().unwrap();
        assert_eq!(dec, vals);
    }

    #[test]
    fn roundtrip_f64_specials_and_quantized() {
        let vals: Vec<f64> = (0..20_000)
            .map(|i| match i % 10 {
                0 => 0.0,
                1 => -0.0,
                2 => f64::NAN,
                3 => f64::INFINITY,
                4 => f64::NEG_INFINITY,
                _ => (i as f64) * 0.1234567 - 500.0,
            })
            .collect();
        let enc = BinnedEncoded::encode_f64(&vals, None).unwrap();
        let dec = enc.decode_f64().unwrap();
        for (a, b) in dec.iter().zip(vals.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Quantized f32-in-f64 (tz = 29)
        let qvals: Vec<f64> = (0..16_384)
            .map(|i| f64::from((i as f32) * 0.25 - 100.0))
            .collect();
        let qenc = BinnedEncoded::encode_f64(&qvals, None).unwrap();
        assert!(qenc.tz >= 23);
        let qdec = qenc.decode_f64().unwrap();
        for (a, b) in qdec.iter().zip(qvals.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
