// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Per-node skewed-bitmap coder (`PHA` layer) for the Inside-Block Split layout.
//!
//! Each internal wavelet-tree node of `n > 0` elements produces a `ceil(n / 8)`-byte partition
//! bitmap, splitting metadata into `node_headers` and bitmap bytes into 4-byte-aligned `body`:
//! 1. **Constant (`AllZero` / `AllOne`)**: 1 marker byte in `node_headers`, 0 bytes in `body`.
//! 2. **Sparse minority bit positions (`SparseOnes` / `SparseZeros`)**: `count * 64 <= n`,
//!    `b & 1` zero pad byte + `count` strictly ascending `u16` positions `< n` in `body`, scanned
//!    directly in `O(count)` for point lookups and prefix sums or scattered into a reusable L1
//!    bitmap buffer right before SIMD merges.
//! 3. **32-lane static Bernoulli byte-rANS (`Rans`)**: 16 static byte-alphabet tables built with
//!    exact integer arithmetic at rational minority-bit probabilities `p_k = (k + 1) / 64` for
//!    `k in 0..16`, `(4 - (b & 3)) & 3` zero pad bytes + `32` `u32` lane states + `u16`
//!    renormalization words in `body`.

#![expect(clippy::cast_possible_truncation)]

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;
use core::ptr;
use core::sync::atomic::AtomicPtr;
use core::sync::atomic::Ordering;

use num_traits::float::FloatCore;

use crate::bytes::log2_f64;
use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::error::pivco_err;
use crate::inspect::Trace;
#[cfg(any(target_arch = "aarch64", test))]
use crate::simd::RansEncSlot16;
use crate::simd::RansEncTables;
use crate::simd::count_pop01238_bytes;
use crate::simd::decode_byte_rans;
use crate::simd::encode_byte_rans_simd;
use crate::simd::reverse_copy_u16_le;
use crate::wire::BitmapMarker;

/// Canonical 32-lane interleaved byte-rANS width (`1` CUDA warp).
const BM_LANES: usize = 32;
/// Byte size of the 32 initial lane states (`32 * 4 = 128` bytes).
pub(crate) const BM_RANS_STATE_BYTES: usize = BM_LANES * 4;

/// Shared `PHA` bitmap-mode gating constants used by both encoder and size estimator.
const BM_PHA_MIN_BYTES: usize = 16;
const BM_SPARSE_MAX_RATIO_INV: usize = 64;
const BM_SPARSE_MIN_SAVINGS_BYTES: usize = 8;
const BM_RANS_MIN_BYTES: usize = BM_RANS_STATE_BYTES + 16;
const BM_RANS_MAX_MINOR_PCT: usize = 34;
const BM_RANS_MIN_SAVINGS_BYTES: usize = 2;
const BM_RANS_SPEED_GATE_PCT: usize = 94;

const BM_PROB_BITS: u32 = 11;
pub(crate) const BM_PROB_SCALE: u32 = 1 << BM_PROB_BITS;
const BM_PROB_MASK: u32 = BM_PROB_SCALE - 1;
pub(crate) const BM_RANS_L: u32 = 1 << 15;
const BM_RECIP_SHIFT: u32 = 43;
const NUM_STATIC_TABLES: usize = BitmapMarker::RANS_TABLES as usize;

/// Denominator `64` for exact rational minority-bit probabilities `p_k = (k + 1) / 64`, `k in 0..16`.
const BERNOULLI_DENOM: u64 = 64;
/// Exact sum of all 256 8-bit Bernoulli weights `(p_num + (64 - p_num))^8 = 64^8 = 2^48`.
const BERNOULLI_WEIGHT_SUM: u128 = 1u128 << 48;

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct ByteEncodeInfo {
    recip: u64,
    x_max: u32,
    freq: u16,
    cumfreq: u16,
}

struct StaticByteTable {
    enc: Box<[ByteEncodeInfo; 256]>,
    /// Decode table packed as `byte_sym | bias << 8 | freq << 19` for both SIMD and scalar paths.
    dec_packed: Box<[u32; BM_PROB_SCALE as usize]>,
    /// `enc` as separate arrays for the SIMD encoder's gathers.
    enc_soa: Box<RansEncTables>,
}

struct StaticByteCatalog {
    tables: [StaticByteTable; NUM_STATIC_TABLES],
    /// Average fixed-point bit cost (`COST_FRAC_BITS`) per byte popcount `w in 0..=8` for each of
    /// the 16 static Bernoulli tables, used for zero-stack table selection.
    pop_costs: [[u32; NUM_STATIC_TABLES]; 9],
    /// Exact `cost_t(0x00)` per static table `t`, used for the `O(1)` commit-gate lower bound.
    min_zero_cost: [u32; NUM_STATIC_TABLES],
    /// Exact `min_{b != 0} ((cost_t(b) - cost_t(0x00)) / popcnt(b))` per static table `t`.
    min_bit_slope: [u32; NUM_STATIC_TABLES],
}

/// How far below the table-cost prediction a byte-rANS payload can come out: renormalization
/// rounds each lane's output to 16-bit words.
const RANS_ESTIMATE_SLACK_BYTES: usize = 2 * BM_LANES;

/// Fixed-point fraction bits of [`StaticByteCatalog::pop_costs`].
const COST_FRAC_BITS: u32 = 16;

static STATIC_CATALOG: AtomicPtr<StaticByteCatalog> = AtomicPtr::new(ptr::null_mut());

#[inline]
fn static_catalog() -> &'static StaticByteCatalog {
    let ptr = STATIC_CATALOG.load(Ordering::Acquire);
    // SAFETY: Any non-null pointer stored in `STATIC_CATALOG` came from `Box::into_raw` in
    // `init_static_catalog` and remains valid for `'static`.
    if let Some(cat) = unsafe { ptr.as_ref() } {
        return cat;
    }
    init_static_catalog()
}

#[cold]
fn init_static_catalog() -> &'static StaticByteCatalog {
    let mut costs_per_table = [[0u32; 256]; NUM_STATIC_TABLES];
    let tables: [StaticByteTable; NUM_STATIC_TABLES] = core::array::from_fn(|table_idx| {
        let (table, cost) = build_bernoulli_table((table_idx + 1) as u64);
        costs_per_table[table_idx] = cost;
        table
    });
    let mut pop_sums = [[0u64; NUM_STATIC_TABLES]; 9];
    let mut pop_counts = [0u64; 9];
    for sym in 0..256usize {
        let w = (sym as u8).count_ones() as usize;
        pop_counts[w] += 1;
        for t in 0..NUM_STATIC_TABLES {
            pop_sums[w][t] += u64::from(costs_per_table[t][sym]);
        }
    }
    let mut pop_costs = [[0u32; NUM_STATIC_TABLES]; 9];
    for w in 0..9 {
        let cnt = pop_counts[w];
        for t in 0..NUM_STATIC_TABLES {
            pop_costs[w][t] = ((pop_sums[w][t] + cnt / 2) / cnt) as u32;
        }
    }
    let mut min_zero_cost = [0u32; NUM_STATIC_TABLES];
    let mut min_bit_slope = [u32::MAX; NUM_STATIC_TABLES];
    for t in 0..NUM_STATIC_TABLES {
        let c0 = costs_per_table[t][0];
        min_zero_cost[t] = c0;
        for sym in 1..256usize {
            let ones = (sym as u8).count_ones();
            let slope = costs_per_table[t][sym].saturating_sub(c0) / ones;
            if slope < min_bit_slope[t] {
                min_bit_slope[t] = slope;
            }
        }
    }
    let new_ptr = Box::into_raw(Box::new(StaticByteCatalog {
        tables,
        pop_costs,
        min_zero_cost,
        min_bit_slope,
    }));
    match STATIC_CATALOG.compare_exchange(
        ptr::null_mut(),
        new_ptr,
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        // SAFETY: `new_ptr` was just allocated via `Box::into_raw` and published for `'static`.
        Ok(_) => unsafe { &*new_ptr },
        Err(existing) => {
            // SAFETY: `new_ptr` was not published; reclaim it and return the winner's `'static` allocation.
            drop(unsafe { Box::from_raw(new_ptr) });
            // SAFETY: `existing` was published by the winning thread and lives for `'static`.
            unsafe { &*existing }
        }
    }
}

#[inline]
fn static_tables() -> &'static [StaticByteTable; NUM_STATIC_TABLES] {
    &static_catalog().tables
}

#[cfg(test)]
pub(crate) fn static_enc_dec_tables(
    table_idx: usize,
) -> (
    &'static RansEncTables,
    &'static [u32; BM_PROB_SCALE as usize],
) {
    let t = &static_tables()[table_idx];
    (&t.enc_soa, &t.dec_packed)
}

/// Computes the exact quantized 256-entry frequency table (`sum == 2048`, each `>= 1`) for rational
/// minority bit probability `p = p_num / 64` using pure integer arithmetic (zero `f64`).
pub(crate) fn compute_bernoulli_freqs(p_num: u64) -> [u16; 256] {
    debug_assert!((1..BERNOULLI_DENOM).contains(&p_num));
    let p_zero = BERNOULLI_DENOM - p_num;

    let mut freqs = [1u16; 256];
    let mut sum_f = 0i32;
    let mut order: [(usize, i128); 256] = [(0, 0); 256];

    for byte_val in 0..256usize {
        let ones = (byte_val as u8).count_ones();
        let zeros = 8 - ones;
        let weight = p_num.pow(ones) * p_zero.pow(zeros);
        let scaled_num = u128::from(weight) * u128::from(BM_PROB_SCALE);
        let floor_q = (scaled_num / BERNOULLI_WEIGHT_SUM) as u16;
        let quantized = floor_q.max(1);
        freqs[byte_val] = quantized;
        sum_f += i32::from(quantized);
        let residual =
            (scaled_num as i128) - (i128::from(quantized) * (BERNOULLI_WEIGHT_SUM as i128));
        order[byte_val] = (byte_val, residual);
    }

    let target = BM_PROB_SCALE as i32;
    if sum_f < target {
        order.sort_by(|lhs, rhs| rhs.1.cmp(&lhs.1).then_with(|| lhs.0.cmp(&rhs.0)));
        for &(sym, _) in order.iter().take((target - sum_f) as usize) {
            freqs[sym] += 1;
        }
    } else if sum_f > target {
        order.sort_by(|lhs, rhs| {
            lhs.1
                .cmp(&rhs.1)
                .then_with(|| freqs[rhs.0].cmp(&freqs[lhs.0]))
                .then_with(|| lhs.0.cmp(&rhs.0))
        });
        let mut surplus = (sum_f - target) as usize;
        while surplus > 0 {
            for &(sym, _) in &order {
                if surplus == 0 {
                    break;
                }
                if freqs[sym] > 1 {
                    freqs[sym] -= 1;
                    surplus -= 1;
                }
            }
        }
    }

    freqs
}

/// Exact rounded Q31 division for states below `freq * 2^20`.
///
/// For `s = k * freq + r`, the rounded product gives `k` precisely when
/// `0 <= k * delta + r * mul + 2^30 < 2^(31 + shift)`, where
/// `delta = mul * freq - 2^(31 + shift)`. Both expressions are linear in
/// `k` and `r`, so checking the four corners proves the entire state range.
#[cfg(any(target_arch = "aarch64", test))]
fn rans_q31_magic(freq: u32, unsigned: bool) -> Option<(u32, i32)> {
    debug_assert!((1..=BM_PROB_SCALE).contains(&freq));
    let shift = if unsigned {
        32 - (freq - 1).leading_zeros()
    } else {
        freq.ilog2()
    };
    let denominator = 1i64 << (31 + shift);
    let floor = denominator / i64::from(freq);
    let max_mul = if unsigned { u32::MAX } else { i32::MAX as u32 };
    for mul in [floor, floor + 1] {
        let mul = mul.min(i64::from(max_mul));
        if unsigned && mul < (1i64 << 31) {
            continue;
        }
        let delta = mul * i64::from(freq) - denominator;
        let half = 1i64 << 30;
        let count = 1i64 << 20;
        let lower = ((count - 1) * delta).min(0) + half;
        let upper = delta.max(count * delta) - mul + half;
        if lower >= 0 && upper < 0 {
            return Some((mul as u32, -(shift as i32)));
        }
    }
    None
}

fn build_bernoulli_table(p_num: u64) -> (StaticByteTable, [u32; 256]) {
    let freqs = compute_bernoulli_freqs(p_num);

    let mut enc: Box<[ByteEncodeInfo; 256]> = vec![ByteEncodeInfo::default(); 256]
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!());
    let mut dec_packed: Box<[u32; BM_PROB_SCALE as usize]> = vec![0u32; BM_PROB_SCALE as usize]
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!());
    let mut cum = 0u32;
    for (byte_val, &freq) in freqs.iter().enumerate() {
        let freq_u32 = u32::from(freq);
        let recip = if freq_u32 == 1 {
            1u64 << BM_RECIP_SHIFT
        } else {
            ((1u64 << BM_RECIP_SHIFT) / u64::from(freq_u32)) + 1
        };
        enc[byte_val] = ByteEncodeInfo {
            recip,
            x_max: freq_u32 << 20,
            freq,
            cumfreq: cum as u16,
        };
        for rem in 0..freq_u32 {
            dec_packed[(cum + rem) as usize] = (byte_val as u32) | (rem << 8) | (freq_u32 << 19);
        }
        cum += freq_u32;
    }
    debug_assert_eq!(cum, BM_PROB_SCALE);

    let mut cost = [0u32; 256];
    for (slot, &freq) in cost.iter_mut().zip(freqs.iter()) {
        let bits = f64::from(BM_PROB_BITS) - log2_f64(f64::from(freq));
        *slot = FloatCore::round(bits * f64::from(1u32 << COST_FRAC_BITS)) as u32;
    }

    #[cfg_attr(
        not(any(target_arch = "x86_64", target_arch = "aarch64", test)),
        expect(
            unused_mut,
            reason = "RansEncTables has no fields on scalar-only targets"
        )
    )]
    let mut enc_soa = Box::new(RansEncTables {
        #[cfg(any(target_arch = "x86_64", test))]
        x_max: [0; 256],
        #[cfg(any(target_arch = "x86_64", test))]
        freq: [0; 256],
        #[cfg(any(target_arch = "x86_64", test))]
        cumfreq: [0; 256],
        #[cfg(target_arch = "x86_64")]
        recip: [0; 256],
        #[cfg(target_arch = "x86_64")]
        avx2_pack: [0; 256],
        #[cfg(any(target_arch = "aarch64", test))]
        slots16: [RansEncSlot16::default(); 256],
    });
    // A uniform sign bit lets the encoder select its quotient kernel once per bitmap.
    #[cfg(any(target_arch = "aarch64", test))]
    let unsigned_q31 = freqs
        .iter()
        .any(|&freq| rans_q31_magic(u32::from(freq), false).is_none());
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", test))]
    for (i, info) in enc.iter().enumerate() {
        let freq_u32 = u32::from(info.freq);
        let cum_u32 = u32::from(info.cumfreq);
        #[cfg(any(target_arch = "aarch64", test))]
        let (mul32, neg_sh) = rans_q31_magic(freq_u32, unsigned_q31)
            .expect("static byte-rANS frequencies admit exact rounded Q31 division");
        #[cfg(any(target_arch = "x86_64", test))]
        {
            enc_soa.x_max[i] = info.x_max;
            enc_soa.freq[i] = freq_u32;
            enc_soa.cumfreq[i] = cum_u32;
        }
        #[cfg(target_arch = "x86_64")]
        {
            enc_soa.recip[i] = info.recip;
            let (mul32, neg_sh) = if freq_u32.is_power_of_two() {
                let l = freq_u32.trailing_zeros() as i32;
                (1u32 << 31, -(31 + l))
            } else {
                let l = (32 - (freq_u32 - 1).leading_zeros()) as i32;
                let m = ((1u64 << (31 + l)) / u64::from(freq_u32)) + 1;
                (m as u32, -(31 + l))
            };
            let shift_u32 = (-neg_sh) as u32;
            debug_assert!(freq_u32 <= 2048 && cum_u32 < 2048 && (31..=42).contains(&shift_u32));
            let meta = freq_u32 | (cum_u32 << 12) | (shift_u32 << 23);
            enc_soa.avx2_pack[i] = u64::from(mul32) | (u64::from(meta) << 32);
        }
        #[cfg(any(target_arch = "aarch64", test))]
        {
            enc_soa.slots16[i] = RansEncSlot16 {
                x_max: info.x_max,
                mul32,
                neg_sh,
                complement_cum: (BM_PROB_SCALE - freq_u32) | (cum_u32 << 16),
            };
        }
    }
    (
        StaticByteTable {
            enc,
            dec_packed,
            enc_soa,
        },
        cost,
    )
}

/// Shared sparse-mode eligibility predicate used by both encoder and cost estimator.
#[inline]
fn sparse_mode_eligible(
    len: usize,
    n_minor: usize,
    sparse_after_marker: usize,
    nbytes: usize,
) -> bool {
    u16::try_from(len).is_ok()
        && sparse_after_marker + BM_SPARSE_MIN_SAVINGS_BYTES < nbytes
        && n_minor
            .checked_mul(BM_SPARSE_MAX_RATIO_INV)
            .is_some_and(|v| v <= len)
}

/// Shared rANS pre-check used by both encoder and cost estimator.
#[inline]
fn rans_mode_eligible(nbytes: usize, len: usize, n_minor: usize) -> bool {
    nbytes >= BM_RANS_MIN_BYTES && n_minor * 100 <= len * BM_RANS_MAX_MINOR_PCT
}

/// Shared speed-aware commit gate for 32-lane static byte-rANS used by both encoder and estimator.
#[inline]
fn rans_passes_commit_gate(
    len: usize,
    depth: usize,
    coded_len: usize,
    total_after_marker: usize,
    nbytes: usize,
) -> bool {
    if coded_len > usize::from(u16::MAX) || total_after_marker + BM_RANS_MIN_SAVINGS_BYTES >= nbytes
    {
        return false;
    }
    // Algebraic form of `100 * (depth * len + total_after_marker * 8) <= 94 * (depth + 1) * len`:
    // `800 * total_after_marker <= (94 - 6 * depth) * len`.
    let Some(budget_pct) =
        BM_RANS_SPEED_GATE_PCT.checked_sub((100 - BM_RANS_SPEED_GATE_PCT) * depth)
    else {
        return false;
    };
    (total_after_marker as u64) * 800 <= (budget_pct as u64) * (len as u64)
}

/// Estimates the bit cost of one internal wavelet-tree node (`len` values, `k_right` ones) under
/// the Inside-Block Split layout (`node_headers` + `body`), using the shared `PHA` gating rules.
pub(crate) fn estimate_node_bitmap_bits(
    len: usize,
    k_right: usize,
    depth: usize,
    both_leaves: bool,
    pha_enabled: bool,
) -> usize {
    if len == 0 {
        return 0;
    }
    if k_right == 0 || k_right == len {
        return 8;
    }

    let nr_bits = if both_leaves { 0 } else { 16 };
    let nbytes = len.div_ceil(8);
    let raw_bits = 8 + nr_bits + nbytes * 8;
    if !pha_enabled || nbytes < BM_PHA_MIN_BYTES {
        return raw_bits;
    }

    let n_minor = k_right.min(len - k_right);
    let sparse_hdr_extra = if both_leaves { 2 } else { 0 };
    // Expected alignment pad in `body` for sparse indices is 0..=1 byte (conservatively use 1).
    let sparse_after_marker = sparse_hdr_extra + 1 + n_minor * 2;
    if sparse_mode_eligible(len, n_minor, sparse_after_marker, nbytes) {
        return 8 + nr_bits + sparse_after_marker * 8;
    }

    if rans_mode_eligible(nbytes, len, n_minor) {
        let p = (n_minor as f64) / (len as f64);
        let h2 = if p > 0.0 && p < 1.0 {
            -p * log2_f64(p) - (1.0 - p) * log2_f64(1.0 - p)
        } else {
            0.0
        };
        let entropy_bytes = FloatCore::ceil((len as f64) * h2 / 8.0) as usize;
        let coded_len = BM_RANS_STATE_BYTES + entropy_bytes;
        // `coded_len: u16` (2B in `node_headers`) + expected 0..=3 pad bytes (2B) + `coded_len`.
        let total_after_marker = 2 + 2 + coded_len;
        if rans_passes_commit_gate(len, depth, coded_len, total_after_marker, nbytes) {
            return 8 + nr_bits + total_after_marker * 8;
        }
    }

    raw_bits
}

/// Emits `n_minor` strictly increasing `u16` minority bit positions `< len` via word-wise
/// `trailing_zeros` straight into pre-reserved `dst` capacity.
fn write_sparse_indices(bm: &[u8], len: usize, n_minor: usize, xor_flip: bool, dst: &mut Vec<u8>) {
    let start_len = dst.len();
    let byte_len = n_minor * 2;
    dst.reserve(byte_len);
    // SAFETY: `dst` reserved `n_minor * 2` bytes; `bm` has `n_minor` minority bits in `0..len`.
    unsafe {
        let out_ptr = dst.as_mut_ptr().add(start_len).cast::<[u8; 2]>();
        let mut written = 0usize;
        let nbytes = len.div_ceil(8);
        let (u64_chunks, tail) = bm[..nbytes].as_chunks::<8>();
        let mut base_bit = 0usize;

        for &chunk in u64_chunks {
            let raw = u64::from_le_bytes(chunk);
            let mut word = if xor_flip { !raw } else { raw };
            let remaining = len - base_bit;
            if remaining < 64 {
                word &= (1u64 << remaining) - 1;
            }
            while word != 0 {
                let tz = word.trailing_zeros() as usize;
                debug_assert!(written < n_minor);
                out_ptr
                    .add(written)
                    .write(((base_bit + tz) as u16).to_le_bytes());
                written += 1;
                word &= word - 1;
            }
            base_bit += 64;
        }

        for &byte in tail {
            let mut b = if xor_flip { !byte } else { byte };
            let remaining = len - base_bit;
            if remaining < 8 {
                b &= (1u8 << remaining) - 1;
            }
            while b != 0 {
                let tz = b.trailing_zeros() as usize;
                debug_assert!(written < n_minor);
                out_ptr
                    .add(written)
                    .write(((base_bit + tz) as u16).to_le_bytes());
                written += 1;
                b &= b - 1;
            }
            base_bit += 8;
        }

        debug_assert_eq!(written, n_minor);
        dst.set_len(start_len + byte_len);
    }
}

/// Encodes one internal node's `len`-bit bitmap (`0 < k_right < len` or constant) into Inside-Block
/// Split `(hdr_out, body_out)` matching `FORMAT.md`.
///
/// `body_out` starts at offset `0` at the beginning of the block's `body` (which sits at 4-byte
/// aligned block offset `b0`), so `body_out.len()` is the exact body offset `b`.
#[expect(clippy::too_many_arguments)]
pub(crate) fn write_split_node_bitmap(
    bm: &[u8],
    len: usize,
    k_right: usize,
    depth: usize,
    both_leaves: bool,
    pha_enabled: bool,
    rans_words: &mut Vec<u16>,
    hdr_out: &mut Vec<u8>,
    body_out: &mut Vec<u8>,
) -> Result<()> {
    if k_right == 0 {
        hdr_out.push(BitmapMarker::AllZero.to_byte());
        return Ok(());
    }
    if k_right == len {
        hdr_out.push(BitmapMarker::AllOne.to_byte());
        return Ok(());
    }

    let kr_u16 = u16::try_from(k_right)
        .map_err(|_| pivco_err!("PIVCO node n_right {k_right} exceeds u16::MAX"))?;
    let nbytes = len.div_ceil(8);
    if !pha_enabled || nbytes < BM_PHA_MIN_BYTES {
        hdr_out.push(BitmapMarker::Raw.to_byte());
        if !both_leaves {
            hdr_out.extend_from_slice(&kr_u16.to_le_bytes());
        }
        body_out.extend_from_slice(&bm[..nbytes]);
        return Ok(());
    }

    let k_left = len - k_right;
    let (n_minor, xor_flip) = if k_right <= k_left {
        (k_right, false)
    } else {
        (k_left, true)
    };
    let body_pos = body_out.len();

    // 1. Sparse minority bit list (`count * 64 <= len`): in `node_headers`, `count: u16` is written
    //    only when `both_leaves` (when `!both_leaves`, `n_right` already determines `count`). In
    //    `body`, `b & 1` zero pad byte aligns the `u16` positions to 2 bytes.
    let sparse_pad = body_pos & 1;
    let sparse_body_bytes = sparse_pad + n_minor * 2;
    let sparse_hdr_extra = if both_leaves { 2 } else { 0 };
    if sparse_mode_eligible(len, n_minor, sparse_hdr_extra + sparse_body_bytes, nbytes) {
        let marker = if xor_flip {
            BitmapMarker::SparseZeros
        } else {
            BitmapMarker::SparseOnes
        };
        hdr_out.push(marker.to_byte());
        if both_leaves {
            hdr_out.extend_from_slice(&(n_minor as u16).to_le_bytes());
        } else {
            hdr_out.extend_from_slice(&kr_u16.to_le_bytes());
        }
        if sparse_pad != 0 {
            body_out.push(0);
        }
        debug_assert!(body_out.len().is_multiple_of(2));
        write_sparse_indices(bm, len, n_minor, xor_flip, body_out);
        return Ok(());
    }

    // 2. 32-lane static Bernoulli byte-rANS: `coded_len: u16` in `node_headers`, and
    //    `(4 - (b & 3)) & 3` zero pad bytes + `states: [u32; 32]` + `words: [u16]` in `body`.
    if rans_mode_eligible(nbytes, len, n_minor) {
        let rans_pad = (4 - (body_pos & 3)) & 3;
        // `coded_len == BM_RANS_STATE_BYTES + rans_words.len() * 2 >= BM_RANS_STATE_BYTES` (`128`),
        // so reject in `O(1)` before touching the catalog or `bm` whenever even 0 emitted words
        // cannot satisfy the commit gate at `(len, depth)`.
        let state_gate = rans_passes_commit_gate(
            len,
            depth,
            BM_RANS_STATE_BYTES,
            2 + rans_pad + BM_RANS_STATE_BYTES,
            nbytes,
        );
        let min_coded = if state_gate {
            let min_bits = min_possible_rans_bits(nbytes, n_minor);
            (BM_RANS_STATE_BYTES + (min_bits as usize).div_ceil(8))
                .saturating_sub(RANS_ESTIMATE_SLACK_BYTES)
                .max(BM_RANS_STATE_BYTES)
        } else {
            usize::MAX
        };
        if state_gate
            && rans_passes_commit_gate(len, depth, min_coded, 2 + rans_pad + min_coded, nbytes)
        {
            let (table_idx, cost_bits) =
                cheapest_static_table(&bm[..nbytes], len, n_minor, xor_flip);
            let est_coded = (BM_RANS_STATE_BYTES + (cost_bits as usize).div_ceil(8))
                .saturating_sub(RANS_ESTIMATE_SLACK_BYTES)
                .max(BM_RANS_STATE_BYTES);
            if rans_passes_commit_gate(len, depth, est_coded, 2 + rans_pad + est_coded, nbytes) {
                let states = encode_static_byte_rans_into(
                    &bm[..nbytes],
                    len,
                    xor_flip,
                    table_idx,
                    rans_words,
                );
                let coded_len = BM_RANS_STATE_BYTES + rans_words.len() * 2;
                let total_after_marker = 2 + rans_pad + coded_len;
                if rans_passes_commit_gate(len, depth, coded_len, total_after_marker, nbytes) {
                    let marker = BitmapMarker::Rans {
                        flip: xor_flip,
                        table: table_idx as u8,
                    };
                    hdr_out.push(marker.to_byte());
                    if !both_leaves {
                        hdr_out.extend_from_slice(&kr_u16.to_le_bytes());
                    }
                    hdr_out.extend_from_slice(&(coded_len as u16).to_le_bytes());
                    if rans_pad > 0 {
                        body_out.extend_from_slice(&[0u8; 3][..rans_pad]);
                    }
                    debug_assert!(body_out.len().is_multiple_of(4));
                    let out_start = body_out.len();
                    body_out.reserve(coded_len);
                    // SAFETY: `body_out` reserved `coded_len == BM_RANS_STATE_BYTES + rans_words.len() * 2`
                    // bytes; all `coded_len` bytes are written before `set_len`.
                    unsafe {
                        let out_ptr = body_out.as_mut_ptr().add(out_start);
                        #[cfg(target_endian = "little")]
                        core::ptr::copy_nonoverlapping(
                            states.as_ptr().cast::<u8>(),
                            out_ptr,
                            BM_RANS_STATE_BYTES,
                        );
                        #[cfg(not(target_endian = "little"))]
                        for (idx, state) in states.iter().enumerate() {
                            let le = state.to_le_bytes();
                            core::ptr::copy_nonoverlapping(le.as_ptr(), out_ptr.add(idx * 4), 4);
                        }
                        reverse_copy_u16_le(rans_words, out_ptr.add(BM_RANS_STATE_BYTES));
                        body_out.set_len(out_start + coded_len);
                    }
                    return Ok(());
                }
            }
        }
    }

    hdr_out.push(BitmapMarker::Raw.to_byte());
    if !both_leaves {
        hdr_out.extend_from_slice(&kr_u16.to_le_bytes());
    }
    body_out.extend_from_slice(&bm[..nbytes]);
    Ok(())
}

/// Sound `O(1)` lower bound on bit cost across all 16 static tables for any bitmap of `nbytes`
/// bytes containing `n_minor` minority bits, rejecting hopeless nodes before touching `bm`.
#[inline]
fn min_possible_rans_bits(nbytes: usize, n_minor: usize) -> u64 {
    let cat = static_catalog();
    let nb = nbytes as u64;
    let nm = n_minor as u64;
    let mut best = u64::MAX;
    for t in 0..NUM_STATIC_TABLES {
        let lb = nb * u64::from(cat.min_zero_cost[t]) + nm * u64::from(cat.min_bit_slope[t]);
        if lb < best {
            best = lb;
        }
    }
    best >> COST_FRAC_BITS
}

/// Selects the static table that minimizes coded bits for `bm[..ceil(len/8)]` (after `xor_flip`
/// and tail masking) and returns `(table_idx, cost_bits)` with zero stack histogram allocation.
///
/// Since every static Bernoulli byte table assigns nearly identical code lengths to bytes sharing
/// the same popcount `w in 0..=8`, counting exact popcount bins `{0, 1, 2, 3, 8}` in SIMD registers
/// and bracketing any remaining `4..=7`-bit bytes using the already-known `n_minor` total matches
/// the full 256-bin byte histogram on both Bernoulli and clustered bitmaps.
fn cheapest_static_table(bm: &[u8], len: usize, n_minor: usize, xor_flip: bool) -> (usize, u64) {
    let nbytes = bm.len();
    let flip = if xor_flip { 0xFFu8 } else { 0x00u8 };
    let mut c = count_pop01238_bytes(&bm[..nbytes - 1], flip);
    let tail_mask = if len.trailing_zeros() >= 3 {
        0xFFu8
    } else {
        (1u8 << (len & 7)) - 1
    };
    let last_w = ((bm[nbytes - 1] ^ flip) & tail_mask).count_ones();
    match last_w {
        0 => c[0] += 1,
        1 => c[1] += 1,
        2 => c[2] += 1,
        3 => c[3] += 1,
        8 => c[4] += 1,
        _ => {}
    }

    let mut h = [0u64; 9];
    h[0] = c[0] as u64;
    h[1] = c[1] as u64;
    h[2] = c[2] as u64;
    h[3] = c[3] as u64;
    h[8] = c[4] as u64;

    let used_bytes = c[0] + c[1] + c[2] + c[3] + c[4];
    let rem_bytes = nbytes.saturating_sub(used_bytes);
    let used_ones = c[1] + 2 * c[2] + 3 * c[3] + 8 * c[4];
    let rem_ones = n_minor.saturating_sub(used_ones);
    if let Some(avg) = rem_ones.checked_div(rem_bytes) {
        let lo = avg.clamp(4, 6);
        let cnt_hi = rem_ones.saturating_sub(lo * rem_bytes).min(rem_bytes);
        h[lo] = (rem_bytes - cnt_hi) as u64;
        h[lo + 1] = cnt_hi as u64;
    }

    let pop_costs = &static_catalog().pop_costs;
    let mut table_costs = [0u64; NUM_STATIC_TABLES];
    for w in 0..9 {
        let cnt = h[w];
        if cnt == 0 {
            continue;
        }
        let row = &pop_costs[w];
        for t in 0..NUM_STATIC_TABLES {
            table_costs[t] += cnt * u64::from(row[t]);
        }
    }

    let mut best_idx = 0usize;
    let mut best_cost = u64::MAX;
    for (t, &cost) in table_costs.iter().enumerate() {
        if cost < best_cost {
            best_cost = cost;
            best_idx = t;
        }
    }
    (best_idx, best_cost >> COST_FRAC_BITS)
}

#[expect(clippy::too_many_arguments)]
#[inline]
unsafe fn encode_rans_group4(
    enc: &[ByteEncodeInfo; 256],
    states: &mut [u32; BM_LANES],
    base_lane: usize,
    b0: u8,
    b1: u8,
    b2: u8,
    b3: u8,
    out_ptr: *mut u16,
    written: &mut usize,
) {
    let i3 = enc[usize::from(b3)];
    let i2 = enc[usize::from(b2)];
    let i1 = enc[usize::from(b1)];
    let i0 = enc[usize::from(b0)];

    let mut s3 = states[base_lane + 3];
    let mut s2 = states[base_lane + 2];
    let mut s1 = states[base_lane + 1];
    let mut s0 = states[base_lane];

    // Renormalize in exact reverse lane order (`base_lane + 3` down to `base_lane`) using
    // branchless speculative writes into pre-reserved `emitted_rev` capacity.
    let e3 = s3 >= i3.x_max;
    // SAFETY: Caller reserved `n_stripes * 32 + 1` words; `written` increments at most once per lane.
    unsafe { *out_ptr.add(*written) = s3 as u16 };
    *written += usize::from(e3);
    s3 = if e3 { s3 >> 16 } else { s3 };

    let e2 = s2 >= i2.x_max;
    // SAFETY: Same capacity invariant as above.
    unsafe { *out_ptr.add(*written) = s2 as u16 };
    *written += usize::from(e2);
    s2 = if e2 { s2 >> 16 } else { s2 };

    let e1 = s1 >= i1.x_max;
    // SAFETY: Same capacity invariant as above.
    unsafe { *out_ptr.add(*written) = s1 as u16 };
    *written += usize::from(e1);
    s1 = if e1 { s1 >> 16 } else { s1 };

    let e0 = s0 >= i0.x_max;
    // SAFETY: Same capacity invariant as above.
    unsafe { *out_ptr.add(*written) = s0 as u16 };
    *written += usize::from(e0);
    s0 = if e0 { s0 >> 16 } else { s0 };

    // Execute all 4 reciprocal divisions independently across wide OOO integer pipes.
    let q3 = ((u64::from(s3).wrapping_mul(i3.recip)) >> BM_RECIP_SHIFT) as u32;
    let q2 = ((u64::from(s2).wrapping_mul(i2.recip)) >> BM_RECIP_SHIFT) as u32;
    let q1 = ((u64::from(s1).wrapping_mul(i1.recip)) >> BM_RECIP_SHIFT) as u32;
    let q0 = ((u64::from(s0).wrapping_mul(i0.recip)) >> BM_RECIP_SHIFT) as u32;

    states[base_lane + 3] =
        (q3 << BM_PROB_BITS) + u32::from(i3.cumfreq) + (s3 - q3 * u32::from(i3.freq));
    states[base_lane + 2] =
        (q2 << BM_PROB_BITS) + u32::from(i2.cumfreq) + (s2 - q2 * u32::from(i2.freq));
    states[base_lane + 1] =
        (q1 << BM_PROB_BITS) + u32::from(i1.cumfreq) + (s1 - q1 * u32::from(i1.freq));
    states[base_lane] =
        (q0 << BM_PROB_BITS) + u32::from(i0.cumfreq) + (s0 - q0 * u32::from(i0.freq));
}

#[inline]
unsafe fn encode_rans_stripe32(
    enc: &[ByteEncodeInfo; 256],
    states: &mut [u32; BM_LANES],
    src32: &[u8; BM_LANES],
    flip: u8,
    out_ptr: *mut u16,
    written: &mut usize,
) {
    // SAFETY: Caller reserved `n_stripes * 32 + 1` words for all stripes.
    unsafe {
        encode_rans_group4(
            enc,
            states,
            28,
            src32[28] ^ flip,
            src32[29] ^ flip,
            src32[30] ^ flip,
            src32[31] ^ flip,
            out_ptr,
            written,
        );
        encode_rans_group4(
            enc,
            states,
            24,
            src32[24] ^ flip,
            src32[25] ^ flip,
            src32[26] ^ flip,
            src32[27] ^ flip,
            out_ptr,
            written,
        );
        encode_rans_group4(
            enc,
            states,
            20,
            src32[20] ^ flip,
            src32[21] ^ flip,
            src32[22] ^ flip,
            src32[23] ^ flip,
            out_ptr,
            written,
        );
        encode_rans_group4(
            enc,
            states,
            16,
            src32[16] ^ flip,
            src32[17] ^ flip,
            src32[18] ^ flip,
            src32[19] ^ flip,
            out_ptr,
            written,
        );
        encode_rans_group4(
            enc,
            states,
            12,
            src32[12] ^ flip,
            src32[13] ^ flip,
            src32[14] ^ flip,
            src32[15] ^ flip,
            out_ptr,
            written,
        );
        encode_rans_group4(
            enc,
            states,
            8,
            src32[8] ^ flip,
            src32[9] ^ flip,
            src32[10] ^ flip,
            src32[11] ^ flip,
            out_ptr,
            written,
        );
        encode_rans_group4(
            enc,
            states,
            4,
            src32[4] ^ flip,
            src32[5] ^ flip,
            src32[6] ^ flip,
            src32[7] ^ flip,
            out_ptr,
            written,
        );
        encode_rans_group4(
            enc,
            states,
            0,
            src32[0] ^ flip,
            src32[1] ^ flip,
            src32[2] ^ flip,
            src32[3] ^ flip,
            out_ptr,
            written,
        );
    }
}

/// Encodes `bm[..ceil(len/8)]` using canonical 32-lane interleaved static Bernoulli byte-rANS,
/// writing emitted renormalization words in reverse into `emitted_rev` and returning final lane
/// states.
pub(crate) fn encode_static_byte_rans_into(
    bm: &[u8],
    len: usize,
    xor_flip: bool,
    table_idx: usize,
    emitted_rev: &mut Vec<u16>,
) -> [u32; BM_LANES] {
    emitted_rev.clear();
    let table = &static_tables()[table_idx];
    let nbytes = bm.len();
    let mut states = [BM_RANS_L; BM_LANES];
    if nbytes == 0 {
        return states;
    }
    let tail_mask = if len.trailing_zeros() >= 3 {
        0xFFu8
    } else {
        (1u8 << (len & 7)) - 1
    };

    let flip = if xor_flip { 0xFFu8 } else { 0 };
    if encode_byte_rans_simd(
        &bm[..nbytes],
        flip,
        tail_mask,
        &table.enc_soa,
        &mut states,
        emitted_rev,
    ) {
        return states;
    }
    encode_static_byte_rans_scalar_into(bm, len, xor_flip, table_idx, emitted_rev)
}

/// Scalar reference implementation of [`encode_static_byte_rans_into`], used as the fallback when
/// no SIMD kernel applies and as the ground-truth reference in SIMD parity tests.
pub(crate) fn encode_static_byte_rans_scalar_into(
    bm: &[u8],
    len: usize,
    xor_flip: bool,
    table_idx: usize,
    emitted_rev: &mut Vec<u16>,
) -> [u32; BM_LANES] {
    emitted_rev.clear();
    let table = &static_tables()[table_idx];
    let nbytes = bm.len();
    let mut states = [BM_RANS_L; BM_LANES];
    if nbytes == 0 {
        return states;
    }
    let tail_mask = if len.trailing_zeros() >= 3 {
        0xFFu8
    } else {
        (1u8 << (len & 7)) - 1
    };
    let n_stripes = nbytes.div_ceil(BM_LANES);
    let flip = if xor_flip { 0xFFu8 } else { 0 };
    // Reserve one word per lane per stripe plus 1 overhang slot for branchless speculative stores.
    emitted_rev.reserve(n_stripes * BM_LANES + 1);
    let out_ptr = emitted_rev.as_mut_ptr();
    let mut written = 0usize;
    let enc = &table.enc;

    // Encode the final (possibly partial or tail-masked) stripe first.
    let last_base = (n_stripes - 1) * BM_LANES;
    let mut tail_stripe = [0u8; BM_LANES];
    for (dst, &b) in tail_stripe.iter_mut().zip(&bm[last_base..nbytes]) {
        *dst = b ^ flip;
    }
    tail_stripe[nbytes - 1 - last_base] &= tail_mask;
    // SAFETY: `emitted_rev` has capacity `>= n_stripes * BM_LANES + 1`.
    unsafe {
        encode_rans_stripe32(enc, &mut states, &tail_stripe, 0, out_ptr, &mut written);
    }

    // Encode all full preceding stripes directly from `bm` with zero intermediate copy.
    let (full_chunks, _) = bm[..last_base].as_chunks::<BM_LANES>();
    for chunk in full_chunks.iter().rev() {
        // SAFETY: Same capacity invariant across the remaining `n_stripes - 1` stripes.
        unsafe {
            encode_rans_stripe32(enc, &mut states, chunk, flip, out_ptr, &mut written);
        }
    }

    // SAFETY: `written <= n_stripes * BM_LANES`, and every slot `0..written` was initialized.
    unsafe { emitted_rev.set_len(written) };
    states
}

/// Decodes a canonical 32-lane interleaved static Bernoulli byte-rANS stream into `out[..nbytes]`,
/// verifying stream exhaustion (`word_pos == words.len()`) and terminal lane states (`== BM_RANS_L`).
pub(crate) fn decode_static_byte_rans<'o>(
    payload: &[u8],
    len: usize,
    xor_flip: bool,
    table_idx: usize,
    out: &'o mut [MaybeUninit<u8>],
) -> Result<&'o mut [u8]> {
    decode_static_byte_rans_traced(payload, len, xor_flip, table_idx, out, &mut ())
}

/// [`decode_static_byte_rans`], reporting each lane step to `trace` when it asks for them, in
/// which case the scalar decoder runs.
pub(crate) fn decode_static_byte_rans_traced<'o>(
    payload: &[u8],
    len: usize,
    xor_flip: bool,
    table_idx: usize,
    out: &'o mut [MaybeUninit<u8>],
    trace: &mut impl Trace,
) -> Result<&'o mut [u8]> {
    pivco_ensure!(
        payload.len() >= BM_RANS_STATE_BYTES
            && (payload.len() - BM_RANS_STATE_BYTES).is_multiple_of(2),
        "Invalid PIVCO byte-rANS payload length {}",
        payload.len()
    );
    let table = &static_tables()[table_idx];
    let dec_packed = &table.dec_packed;
    let mut states = [0u32; BM_LANES];
    let mut bad_init = false;
    for (lane_state, chunk) in states
        .iter_mut()
        .zip(payload[..BM_RANS_STATE_BYTES].as_chunks::<4>().0.iter())
    {
        let s = u32::from_le_bytes(*chunk);
        bad_init |= s < BM_RANS_L;
        *lane_state = s;
    }
    if bad_init {
        let bad = states.iter().copied().find(|&s| s < BM_RANS_L).unwrap_or(0);
        return Err(pivco_err!("Invalid PIVCO byte-rANS initial state {bad}"));
    }
    let words = payload[BM_RANS_STATE_BYTES..].as_chunks::<2>().0;
    let mut word_pos = 0usize;
    let nbytes = out.len();
    let xor_mask = if xor_flip { 0xFFu8 } else { 0x00u8 };
    // The SIMD decoder, where there is one, does every stripe; the scalar loop then has none.
    let simd = if trace.wants_rans_steps() {
        None
    } else {
        decode_byte_rans(
            &mut states,
            &table.dec_packed,
            words,
            xor_mask,
            BM_RANS_L,
            out,
        )
    };
    let n_stripes = match simd {
        Some(read) => {
            word_pos = read?;
            0
        }
        None => nbytes.div_ceil(BM_LANES),
    };

    for stripe in 0..n_stripes {
        let stripe_base = stripe * BM_LANES;
        let mut sub_off = 0usize;
        while sub_off < BM_LANES {
            let base = stripe_base + sub_off;
            let mut next = [0u32; 8];

            if base + 8 <= nbytes {
                let dst = &mut out[base..base + 8];
                for lane in 0..8 {
                    let state = states[sub_off + lane];
                    let packed = dec_packed[(state & BM_PROB_MASK) as usize];
                    let byte_sym = (packed & 0xFF) as u8;
                    let bias = (packed >> 8) & 0x7FF;
                    let freq = packed >> 19;
                    dst[lane].write(byte_sym ^ xor_mask);
                    next[lane] = freq * (state >> BM_PROB_BITS) + bias;
                }
            } else {
                let mut syms = [0u8; 8];
                for lane in 0..8 {
                    let state = states[sub_off + lane];
                    let packed = dec_packed[(state & BM_PROB_MASK) as usize];
                    let byte_sym = (packed & 0xFF) as u8;
                    let bias = (packed >> 8) & 0x7FF;
                    let freq = packed >> 19;
                    syms[lane] = byte_sym ^ xor_mask;
                    next[lane] = freq * (state >> BM_PROB_BITS) + bias;
                }
                if base < nbytes {
                    let valid = (nbytes - base).min(8);
                    for j in 0..valid {
                        out[base + j].write(syms[j]);
                    }
                }
            }

            if word_pos + 8 <= words.len() {
                for lane in 0..8 {
                    let state = next[lane];
                    let need = state < BM_RANS_L;
                    // SAFETY: `word_pos + 8 <= words.len()` and `word_pos` increments at most 8 times.
                    let word = u32::from(u16::from_le_bytes(*unsafe {
                        words.get_unchecked(word_pos)
                    }));
                    trace.rans_step(
                        base + lane,
                        states[sub_off + lane],
                        need.then_some(word_pos),
                    );
                    states[sub_off + lane] = if need { (state << 16) | word } else { state };
                    word_pos += usize::from(need);
                }
            } else {
                for lane in 0..8 {
                    let mut state = next[lane];
                    trace.rans_step(
                        base + lane,
                        states[sub_off + lane],
                        (state < BM_RANS_L).then_some(word_pos),
                    );
                    if state < BM_RANS_L {
                        pivco_ensure!(
                            word_pos < words.len(),
                            "Truncated PIVCO byte-rANS renormalization word stream"
                        );
                        let word = u32::from(u16::from_le_bytes(words[word_pos]));
                        word_pos += 1;
                        state = (state << 16) | word;
                    }
                    states[sub_off + lane] = state;
                }
            }

            sub_off += 8;
        }
    }

    pivco_ensure_eq!(
        word_pos,
        words.len(),
        "Trailing words in PIVCO byte-rANS stream"
    );
    let mut bad_term = 0u32;
    for &s in &states {
        bad_term |= s ^ BM_RANS_L;
    }
    pivco_ensure!(bad_term == 0, "Corrupt PIVCO byte-rANS terminal lane state");

    // SAFETY: Every element in `0..nbytes` was written above across `0..n_stripes`.
    let init = unsafe { core::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), nbytes) };
    if (len & 7) != 0 && nbytes > 0 {
        init[nbytes - 1] &= (1u8 << (len & 7)) - 1;
    }
    Ok(init)
}

/// Validates that `count >= 1` and `count * 64 <= len`.
#[inline]
fn validate_sparse_count(count: usize, len: usize) -> Result<()> {
    pivco_ensure!(
        count >= 1
            && count <= len
            && count
                .checked_mul(BM_SPARSE_MAX_RATIO_INV)
                .is_some_and(|v| v <= len),
        "Invalid PIVCO sparse index count {count} for length {len}"
    );
    Ok(())
}

/// Validates that `coded_len >= 128` and `(coded_len - 128) % 2 == 0`.
#[inline]
fn validate_rans_coded_len(coded_len: usize) -> Result<()> {
    pivco_ensure!(
        coded_len >= BM_RANS_STATE_BYTES && (coded_len - BM_RANS_STATE_BYTES).is_multiple_of(2),
        "Invalid PIVCO byte-rANS coded_len {coded_len}"
    );
    Ok(())
}

/// Validates the `b & 1` zero alignment pad byte and `2 * count`-byte `u16` index slice in `body`,
/// advancing `*bcur` past the sparse bitmap and returning `(idx_start, idx_bytes)`.
#[inline]
pub(crate) fn parse_sparse_body<'a>(
    body: &'a [u8],
    bcur: &mut usize,
    count: usize,
    len: usize,
) -> Result<(usize, &'a [u8])> {
    validate_sparse_count(count, len)?;
    let pad = *bcur & 1;
    let idx_start = bcur
        .checked_add(pad)
        .filter(|&s| s <= body.len())
        .ok_or_else(|| pivco_err!("Truncated PIVCO sparse bitmap alignment pad"))?;
    if pad != 0 {
        pivco_ensure_eq!(
            body[*bcur],
            0,
            "Non-zero PIVCO sparse bitmap pad byte {:#04x}",
            body[*bcur]
        );
    }
    let byte_len = count
        .checked_mul(2)
        .ok_or_else(|| pivco_err!("PIVCO sparse byte length overflow"))?;
    let end = idx_start
        .checked_add(byte_len)
        .filter(|&e| e <= body.len())
        .ok_or_else(|| pivco_err!("Truncated PIVCO sparse bitmap indices ({byte_len} bytes)"))?;
    *bcur = end;
    Ok((idx_start, &body[idx_start..end]))
}

/// Validates `coded_len`, the `(4 - (b & 3)) & 3` zero alignment pad bytes, and the `coded_len`
/// payload slice in `body`, advancing `*bcur` and returning `(states_start, payload)`.
#[inline]
pub(crate) fn parse_rans_body<'a>(
    body: &'a [u8],
    bcur: &mut usize,
    coded_len: usize,
) -> Result<(usize, &'a [u8])> {
    validate_rans_coded_len(coded_len)?;
    let pad = (4 - (*bcur & 3)) & 3;
    let states_start = bcur
        .checked_add(pad)
        .filter(|&s| s <= body.len())
        .ok_or_else(|| pivco_err!("Truncated PIVCO byte-rANS alignment pad"))?;
    for &p in &body[*bcur..states_start] {
        pivco_ensure_eq!(p, 0, "Non-zero PIVCO byte-rANS pad byte {p:#04x}");
    }
    let end = states_start
        .checked_add(coded_len)
        .filter(|&e| e <= body.len())
        .ok_or_else(|| pivco_err!("Truncated PIVCO byte-rANS payload ({coded_len} bytes)"))?;
    *bcur = end;
    Ok((states_start, &body[states_start..end]))
}

/// Validates strictly ascending `u16` indices `< len` in `idx_bytes` and scatters them into
/// `out[..len.div_ceil(8)]` (`invert == false` => `SparseOnes`, `true` => `SparseZeros`).
pub(crate) fn scatter_sparse_indices<'s>(
    idx_bytes: &[u8],
    len: usize,
    invert: bool,
    out: &'s mut [MaybeUninit<u8>],
) -> Result<&'s mut [u8]> {
    let nbytes = len.div_ceil(8);
    pivco_ensure!(
        out.len() >= nbytes,
        "PIVCO sparse bitmap buffer too small ({} < {nbytes})",
        out.len()
    );
    let fill = if invert { 0xFFu8 } else { 0x00u8 };
    for slot in &mut out[..nbytes] {
        slot.write(fill);
    }
    // SAFETY: Every byte in `out[..nbytes]` was initialized above.
    let dense = unsafe { core::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), nbytes) };
    let mut prev: Option<usize> = None;
    for &[lo, hi] in idx_bytes.as_chunks::<2>().0 {
        let idx = usize::from(u16::from_le_bytes([lo, hi]));
        pivco_ensure!(
            idx < len,
            "PIVCO sparse index {idx} out of bounds for length {len}"
        );
        if let Some(p) = prev {
            pivco_ensure!(
                idx > p,
                "PIVCO sparse indices must be strictly increasing ({idx} <= {p})"
            );
        }
        prev = Some(idx);
        if invert {
            dense[idx >> 3] &= !(1u8 << (idx & 7));
        } else {
            dense[idx >> 3] |= 1u8 << (idx & 7);
        }
    }
    if invert && (len & 7) != 0 && nbytes > 0 {
        dense[nbytes - 1] &= (1u8 << (len & 7)) - 1;
    }
    Ok(dense)
}

/// Validates all `u16` indices in `idx_bytes` (`< len` and strictly increasing) and returns
/// `(bit_at_pos, ones_before_pos)` without materializing a dense bitmap.
pub(crate) fn scan_sparse_at(
    idx_bytes: &[u8],
    len: usize,
    pos: usize,
    invert: bool,
) -> Result<(bool, usize)> {
    let mut prev: Option<usize> = None;
    let mut minor_before = 0usize;
    let mut is_minor = false;
    for &[lo, hi] in idx_bytes.as_chunks::<2>().0 {
        let idx = usize::from(u16::from_le_bytes([lo, hi]));
        pivco_ensure!(
            idx < len,
            "PIVCO sparse index {idx} out of bounds for length {len}"
        );
        if let Some(p) = prev {
            pivco_ensure!(
                idx > p,
                "PIVCO sparse indices must be strictly increasing ({idx} <= {p})"
            );
        }
        prev = Some(idx);
        if idx < pos {
            minor_before += 1;
        } else if idx == pos {
            is_minor = true;
        }
    }
    if invert {
        Ok((!is_minor, pos - minor_before))
    } else {
        Ok((is_minor, minor_before))
    }
}

/// Validates all `u16` indices in `idx_bytes` (`< len` and strictly increasing) and returns
/// `rank1(prefix_len)` (`1`-bits in `0..prefix_len`) without materializing a dense bitmap.
pub(crate) fn scan_sparse_prefix(
    idx_bytes: &[u8],
    len: usize,
    prefix_len: usize,
    invert: bool,
) -> Result<usize> {
    let mut prev: Option<usize> = None;
    let mut minor_before = 0usize;
    for &[lo, hi] in idx_bytes.as_chunks::<2>().0 {
        let idx = usize::from(u16::from_le_bytes([lo, hi]));
        pivco_ensure!(
            idx < len,
            "PIVCO sparse index {idx} out of bounds for length {len}"
        );
        if let Some(p) = prev {
            pivco_ensure!(
                idx > p,
                "PIVCO sparse indices must be strictly increasing ({idx} <= {p})"
            );
        }
        prev = Some(idx);
        if idx < prefix_len {
            minor_before += 1;
        }
    }
    if invert {
        Ok(prefix_len - minor_before)
    } else {
        Ok(minor_before)
    }
}

/// Returns `&scratch[..nbytes]` as an initialized byte slice once a bitmap was decoded into it.
///
/// # Safety
///
/// `scratch.len() >= nbytes` and every byte in `scratch[..nbytes]` must be initialized.
#[inline]
pub(crate) unsafe fn scratch_as_init(scratch: &[MaybeUninit<u8>], nbytes: usize) -> &[u8] {
    debug_assert!(scratch.len() >= nbytes);
    // SAFETY: Caller guarantees `scratch[..nbytes]` is in-bounds and initialized.
    unsafe { core::slice::from_raw_parts(scratch.as_ptr().cast::<u8>(), nbytes) }
}
