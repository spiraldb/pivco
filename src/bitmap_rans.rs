// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Per-node skewed-bitmap coder (`PHA` layer for `vortex-pivco`).
//!
//! Each internal wavelet-tree node of `n` elements produces a `ceil(n/8)`-byte partition bitmap.
//! Near-balanced bitmaps are emitted raw (`0` bytes header beyond 1 marker byte, decoded straight
//! from the wire buffer with zero copy). Skewed bitmaps compress via:
//! 1. **Constant (`AllZero` / `AllOne`)**: `0` payload bytes.
//! 2. **Sparse minority bit indices (`SparseOne` / `SparseZero`)**: `2` bytes per minority bit when
//!    density `<= 1/64`, decoded via `memset` + bit scatter (or scanned directly in `O(count)` for
//!    top-down `scalar_at`).
//! 3. **Pre-built static Bernoulli byte-rANS (`StaticByteRans`)**: 16 static byte-alphabet tables
//!    built with exact integer arithmetic at rational minority bit probabilities `p_k = (k + 1) / 64`
//!    for `k in 0..16` (`1` recipe byte on wire -> zero table header and bit-exact across
//!    languages/architectures), decoded with canonical `32`-lane (`1` CUDA warp) interleaved rANS
//!    at **8 bits per rANS step**.

#![expect(clippy::cast_possible_truncation)]

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

use num_traits::float::FloatCore;
use once_cell::race::OnceBox;

use crate::error::Result;
use crate::error::pivco_ensure;
use crate::error::pivco_ensure_eq;
use crate::inspect::Field;
use crate::inspect::Trace;

use crate::simd::RansEncTables;
use crate::simd::decode_byte_rans;
use crate::simd::encode_byte_rans_simd;
use crate::simd::popcount_bits;
use crate::wire::BitmapMarker;

/// Canonical 32-lane interleaved byte-rANS width (`1` CUDA warp).
pub(crate) const BM_LANES: usize = 32;
/// Byte size of the 32 initial lane states (`32 * 4 = 128` bytes).
const BM_RANS_STATE_BYTES: usize = BM_LANES * 4;

/// Shared PHA bitmap-mode gating constants used by both encoder and size estimator.
const BM_PHA_MIN_BYTES: usize = 16;
const BM_SPARSE_MAX_RATIO_INV: usize = 64;
const BM_SPARSE_MIN_SAVINGS_BYTES: usize = 8;
const BM_RANS_MIN_BYTES: usize = BM_RANS_STATE_BYTES + 16;
const BM_RANS_MAX_MINOR_PCT: usize = 34;
const BM_RANS_MIN_SAVINGS_BYTES: usize = 2;
const BM_RANS_SPEED_GATE_PCT: usize = 94;

const BM_PROB_BITS: u32 = 11;
const BM_PROB_SCALE: u32 = 1 << BM_PROB_BITS;
const BM_PROB_MASK: u32 = BM_PROB_SCALE - 1;
const BM_RANS_L: u32 = 1 << 15;
const BM_RECIP_SHIFT: u32 = 43;
const NUM_STATIC_TABLES: usize = 16;

/// Denominator `64` for exact rational minority-bit probabilities `p_k = (k + 1) / 64`, `k in 0..16`.
const BERNOULLI_DENOM: u64 = 64;
/// Exact sum of all 256 8-bit Bernoulli weights `(p_num + (64 - p_num))^8 = 64^8 = 2^48`.
const BERNOULLI_WEIGHT_SUM: u128 = 1u128 << 48;

#[derive(Clone, Copy, Default)]
struct ByteDecodeSlot {
    freq: u16,
    bias: u16,
    byte_sym: u8,
    _pad: [u8; 3],
}

#[derive(Clone, Copy, Default)]
struct ByteEncodeInfo {
    freq: u32,
    cumfreq: u32,
    x_max: u32,
    recip: u64,
}

struct StaticByteTable {
    enc: Box<[ByteEncodeInfo; 256]>,
    dec: Box<[ByteDecodeSlot; BM_PROB_SCALE as usize]>,
    /// `dec` packed as `byte_sym | bias << 8 | freq << 19` for the SIMD decoder.
    dec_packed: Box<[u32; BM_PROB_SCALE as usize]>,
    /// Encoder-only code length of each byte value in `1 / 2^COST_FRAC_BITS` bits
    /// (`-log2(freq / BM_PROB_SCALE)`), used to pick the cheapest table for a bitmap.
    cost: Box<[u32; 256]>,
    /// `enc` as separate arrays for the SIMD encoder's gathers.
    enc_soa: Box<RansEncTables>,
}

/// How far below the table-cost prediction a byte-rANS payload can come out: renormalization
/// rounds each lane's output to 16-bit words.
const RANS_ESTIMATE_SLACK_BYTES: usize = 2 * BM_LANES;

/// Fixed-point fraction bits of [`StaticByteTable::cost`].
const COST_FRAC_BITS: u32 = 16;

static STATIC_TABLES: OnceBox<Vec<StaticByteTable>> = OnceBox::new();

#[inline]
fn static_tables() -> &'static [StaticByteTable] {
    STATIC_TABLES.get_or_init(|| {
        Box::new(
            (0..NUM_STATIC_TABLES)
                .map(|table_idx| build_bernoulli_table((table_idx + 1) as u64))
                .collect(),
        )
    })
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

fn build_bernoulli_table(p_num: u64) -> StaticByteTable {
    let freqs = compute_bernoulli_freqs(p_num);

    let mut enc: Box<[ByteEncodeInfo; 256]> = vec![ByteEncodeInfo::default(); 256]
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!());
    let mut dec: Box<[ByteDecodeSlot; BM_PROB_SCALE as usize]> =
        vec![ByteDecodeSlot::default(); BM_PROB_SCALE as usize]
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
            freq: freq_u32,
            cumfreq: cum,
            x_max: freq_u32 << 20,
            recip,
        };
        for rem in 0..freq_u32 {
            dec[(cum + rem) as usize] = ByteDecodeSlot {
                freq,
                bias: rem as u16,
                byte_sym: byte_val as u8,
                _pad: [0; 3],
            };
        }
        cum += freq_u32;
    }
    debug_assert_eq!(cum, BM_PROB_SCALE);

    let mut dec_packed: Box<[u32; BM_PROB_SCALE as usize]> = vec![0u32; BM_PROB_SCALE as usize]
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!());
    for (packed, slot) in dec_packed.iter_mut().zip(dec.iter()) {
        *packed =
            u32::from(slot.byte_sym) | (u32::from(slot.bias) << 8) | (u32::from(slot.freq) << 19);
    }

    let mut cost = Box::new([0u32; 256]);
    for (slot, &freq) in cost.iter_mut().zip(freqs.iter()) {
        let bits = f64::from(BM_PROB_BITS) - log2_f64(f64::from(freq));
        *slot = FloatCore::round(bits * f64::from(1u32 << COST_FRAC_BITS)) as u32;
    }

    let mut enc_soa = Box::new(RansEncTables {
        x_max: [0; 256],
        freq: [0; 256],
        cumfreq: [0; 256],
        recip: [0; 256],
    });
    for (i, info) in enc.iter().enumerate() {
        enc_soa.x_max[i] = info.x_max;
        enc_soa.freq[i] = info.freq;
        enc_soa.cumfreq[i] = info.cumfreq;
        enc_soa.recip[i] = info.recip;
    }
    StaticByteTable {
        enc,
        dec,
        dec_packed,
        cost,
        enc_soa,
    }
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
    let lhs = 100u128 * (depth as u128 * len as u128 + total_after_marker as u128 * 8);
    let rhs = (BM_RANS_SPEED_GATE_PCT as u128) * ((depth + 1) as u128) * (len as u128);
    lhs <= rhs
}

/// Estimates compressed bit length (including the 1-byte marker and alignment padding) for one
/// internal wavelet-tree node bitmap of `len` elements and `k_right` right-going elements using
/// the exact shared `PHA` gating constants.
pub(crate) fn estimate_node_bitmap_bits(
    len: usize,
    k_right: usize,
    depth: usize,
    pha_enabled: bool,
) -> usize {
    if len == 0 {
        return 0;
    }
    if k_right == 0 || k_right == len {
        return 8;
    }

    let nbytes = len.div_ceil(8);
    let raw_bits = (1 + nbytes) * 8;
    if !pha_enabled || nbytes < BM_PHA_MIN_BYTES {
        return raw_bits;
    }

    let n_minor = k_right.min(len - k_right);
    // Expected alignment pad for sparse header is 0..=1 byte (conservatively use 1 byte).
    let sparse_after_marker = 1 + 2 + n_minor * 2;
    if sparse_mode_eligible(len, n_minor, sparse_after_marker, nbytes) {
        return (1 + sparse_after_marker) * 8;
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
        // Expected alignment pad for 4-byte aligned states is 0..=3 bytes (conservatively use 2).
        let total_after_marker = 2 + 2 + coded_len;
        if rans_passes_commit_gate(len, depth, coded_len, total_after_marker, nbytes) {
            return (1 + total_after_marker) * 8;
        }
    }

    raw_bits
}

/// `no_std`-compatible `log2` for positive normal `f64` values (used by the entropy estimator).
pub(crate) fn log2_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let ln_m = 2.0
        * t
        * (1.0
            + t2 * (1.0 / 3.0
                + t2 * (1.0 / 5.0
                    + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0 + t2 * (1.0 / 11.0 + t2 / 13.0))))));
    f64::from(exp) + ln_m * core::f64::consts::LOG2_E
}

/// Emits strictly increasing `u16` minority bit positions `< len` via word-wise `trailing_zeros`.
fn write_sparse_indices(bm: &[u8], len: usize, xor_flip: bool, dst: &mut Vec<u8>) {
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
            dst.extend_from_slice(&((base_bit + tz) as u16).to_le_bytes());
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
            dst.extend_from_slice(&((base_bit + tz) as u16).to_le_bytes());
            b &= b - 1;
        }
        base_bit += 8;
    }
}

/// Writes an `n`-bit node bitmap into `dst` using canonical 32-lane static byte-rANS when `PHA`
/// is enabled and profitable, reusing `rans_words` to avoid per-node heap allocations.
///
/// Alignment padding is relative to `dst[origin..]`, the start of the block being written, so
/// a block can be written at any offset of a larger buffer.
#[expect(clippy::too_many_arguments)]
pub(crate) fn write_node_bitmap(
    bm: &[u8],
    len: usize,
    k_right: usize,
    depth: usize,
    pha_enabled: bool,
    rans_words: &mut Vec<u16>,
    dst: &mut Vec<u8>,
    origin: usize,
) {
    let nbytes = len.div_ceil(8);
    if k_right == 0 {
        dst.push(BitmapMarker::AllZero.to_byte());
        return;
    }
    if k_right == len {
        dst.push(BitmapMarker::AllOne.to_byte());
        return;
    }

    if !pha_enabled || nbytes < BM_PHA_MIN_BYTES {
        dst.push(BitmapMarker::Raw.to_byte());
        dst.extend_from_slice(&bm[..nbytes]);
        return;
    }

    let k_left = len - k_right;
    let (n_minor, xor_flip) = if k_right <= k_left {
        (k_right, false)
    } else {
        (k_left, true)
    };

    let marker_pos = dst.len() - origin;

    // 1. Ultra-sparse minority bit list (`<= 1.56%` minority): pad 0..=1 byte so `n_minor: u16`
    //    and `indices: [u16]` start at an even (`% 2 == 0`) offset for natural `u16` loads.
    let sparse_pad = (marker_pos + 1) & 1;
    let sparse_after_marker = sparse_pad + 2 + n_minor * 2;
    if sparse_mode_eligible(len, n_minor, sparse_after_marker, nbytes) {
        let marker = if xor_flip {
            BitmapMarker::SparseZeros
        } else {
            BitmapMarker::SparseOnes
        };
        dst.push(marker.to_byte());
        if sparse_pad > 0 {
            dst.push(0);
        }
        debug_assert!((dst.len() - origin).is_multiple_of(2));
        dst.extend_from_slice(&(n_minor as u16).to_le_bytes());
        write_sparse_indices(bm, len, xor_flip, dst);
        return;
    }

    // 2. Canonical 32-lane static Bernoulli byte-rANS (`1` CUDA warp): pad 0..=3 bytes so
    //    `coded_len: u16` sits at `states_pos - 2` (`% 2 == 0`) and `states: [u32; 32]` +
    //    `words: [u16]` start at `states_pos` (`% 4 == 0`) for natural `u32`/`u16` loads.
    if rans_mode_eligible(nbytes, len, n_minor) {
        let (table_idx, cost_bits) = cheapest_static_table(&bm[..nbytes], len, xor_flip);
        // The table costs predict the coded size to within a few words per lane, so skip
        // encoding a bitmap whose prediction fails the gate even with that slack.
        let est_coded = (BM_RANS_STATE_BYTES + (cost_bits as usize).div_ceil(8))
            .saturating_sub(RANS_ESTIMATE_SLACK_BYTES);
        if !rans_passes_commit_gate(len, depth, est_coded, est_coded, nbytes) {
            dst.push(BitmapMarker::Raw.to_byte());
            dst.extend_from_slice(&bm[..nbytes]);
            return;
        }
        let states =
            encode_static_byte_rans_into(&bm[..nbytes], len, xor_flip, table_idx, rans_words);
        let coded_len = BM_RANS_STATE_BYTES + rans_words.len() * 2;
        let states_pos = (marker_pos + 6) & !3;
        let coded_len_pos = states_pos - 2;
        let rans_pad = coded_len_pos - (marker_pos + 1);
        let total_after_marker = rans_pad + 2 + coded_len;
        if rans_passes_commit_gate(len, depth, coded_len, total_after_marker, nbytes) {
            let marker = BitmapMarker::Rans {
                flip: xor_flip,
                table: table_idx as u8,
            };
            dst.push(marker.to_byte());
            if rans_pad > 0 {
                dst.extend_from_slice(&[0u8; 3][..rans_pad]);
            }
            debug_assert_eq!(dst.len() - origin, coded_len_pos);
            dst.extend_from_slice(&(coded_len as u16).to_le_bytes());
            debug_assert_eq!(dst.len() - origin, states_pos);
            dst.reserve(coded_len);
            for state in states {
                dst.extend_from_slice(&state.to_le_bytes());
            }
            for &word in rans_words.iter().rev() {
                dst.extend_from_slice(&word.to_le_bytes());
            }
            return;
        }
    }

    dst.push(BitmapMarker::Raw.to_byte());
    dst.extend_from_slice(&bm[..nbytes]);
}

/// Returns the static table that codes `bm[..ceil(len/8)]` (after `xor_flip` and tail masking)
/// in the fewest bits.
///
/// The bit density alone picks a poor table when minority bits cluster within bytes, which is
/// common on real data, so this sums each table's exact per-byte code lengths over the bitmap's
/// byte histogram. Ties go to the lower index. Decoders read the table id from the marker, so the
/// choice is encoder-only.
/// Returns the static table that codes `bm` in the fewest bits, and that cost in bits.
fn cheapest_static_table(bm: &[u8], len: usize, xor_flip: bool) -> (usize, u64) {
    let nbytes = bm.len();
    let flip = if xor_flip { 0xFFu8 } else { 0 };
    // Four stripes keep runs of one byte value from serializing on a single counter.
    let mut stripes = [[0u32; 256]; 4];
    let (quads, rest) = bm[..nbytes - 1].as_chunks::<4>();
    for q in quads {
        for (stripe, &byte) in stripes.iter_mut().zip(q) {
            stripe[usize::from(byte ^ flip)] += 1;
        }
    }
    for &byte in rest {
        stripes[0][usize::from(byte ^ flip)] += 1;
    }
    let mut hist = [0u32; 256];
    for (i, h) in hist.iter_mut().enumerate() {
        *h = stripes[0][i] + stripes[1][i] + stripes[2][i] + stripes[3][i];
    }
    let tail_mask = if len.trailing_zeros() >= 3 {
        0xFFu8
    } else {
        (1u8 << (len & 7)) - 1
    };
    hist[usize::from((bm[nbytes - 1] ^ flip) & tail_mask)] += 1;

    let mut best_idx = 0usize;
    let mut best_cost = u64::MAX;
    for (table_idx, table) in static_tables().iter().enumerate() {
        let cost: u64 = hist
            .iter()
            .zip(table.cost.iter())
            .map(|(&count, &bits)| u64::from(count) * u64::from(bits))
            .sum();
        if cost < best_cost {
            best_cost = cost;
            best_idx = table_idx;
        }
    }
    (best_idx, best_cost >> COST_FRAC_BITS)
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
    let tail_mask = if len.trailing_zeros() >= 3 {
        0xFFu8
    } else {
        (1u8 << (len & 7)) - 1
    };

    let n_stripes = nbytes.div_ceil(BM_LANES);
    let mut states = [BM_RANS_L; BM_LANES];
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
    // Each lane emits at most one word per stripe.
    emitted_rev.reserve(n_stripes * BM_LANES);
    let mut stripe_bytes = [0u8; BM_LANES];

    for stripe in (0..n_stripes).rev() {
        let base = stripe * BM_LANES;
        let end = (base + BM_LANES).min(nbytes);
        // Only the last stripe is partial; its missing lanes code byte 0.
        stripe_bytes.fill(0);
        for (dst, &b) in stripe_bytes.iter_mut().zip(&bm[base..end]) {
            *dst = b ^ flip;
        }
        if end == nbytes {
            stripe_bytes[nbytes - 1 - base] &= tail_mask;
        }
        for lane in (0..BM_LANES).rev() {
            let info = table.enc[usize::from(stripe_bytes[lane])];
            let mut state = states[lane];
            if state >= info.x_max {
                emitted_rev.push(state as u16);
                state >>= 16;
            }
            let quot = ((u64::from(state).wrapping_mul(info.recip)) >> BM_RECIP_SHIFT) as u32;
            let rem = state - quot * info.freq;
            states[lane] = (quot << BM_PROB_BITS) + info.cumfreq + rem;
        }
    }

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
    pivco_ensure!(
        payload.len() >= BM_RANS_STATE_BYTES
            && (payload.len() - BM_RANS_STATE_BYTES).is_multiple_of(2),
        "Invalid PIVCO byte-rANS payload length {}",
        payload.len()
    );
    let table = &static_tables()[table_idx];
    let dec = &table.dec;
    let mut states = [0u32; BM_LANES];
    for (lane_state, chunk) in states
        .iter_mut()
        .zip(payload[..BM_RANS_STATE_BYTES].as_chunks::<4>().0.iter())
    {
        let s = u32::from_le_bytes(*chunk);
        pivco_ensure!(s >= BM_RANS_L, "Invalid PIVCO byte-rANS initial state {s}");
        *lane_state = s;
    }
    let words = payload[BM_RANS_STATE_BYTES..].as_chunks::<2>().0;
    let mut word_pos = 0usize;
    let nbytes = out.len();
    let xor_mask = if xor_flip { 0xFFu8 } else { 0x00u8 };
    // The SIMD decoder, where there is one, does every stripe; the scalar loop then has none.
    let n_stripes = match decode_byte_rans(
        &mut states,
        &table.dec_packed,
        words,
        xor_mask,
        BM_RANS_L,
        out,
    ) {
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
                    let entry = dec[(state & BM_PROB_MASK) as usize];
                    dst[lane].write(entry.byte_sym ^ xor_mask);
                    next[lane] =
                        u32::from(entry.freq) * (state >> BM_PROB_BITS) + u32::from(entry.bias);
                }
            } else {
                let mut syms = [0u8; 8];
                for lane in 0..8 {
                    let state = states[sub_off + lane];
                    let entry = dec[(state & BM_PROB_MASK) as usize];
                    syms[lane] = entry.byte_sym ^ xor_mask;
                    next[lane] =
                        u32::from(entry.freq) * (state >> BM_PROB_BITS) + u32::from(entry.bias);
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
                    states[sub_off + lane] = if need { (state << 16) | word } else { state };
                    word_pos += usize::from(need);
                }
            } else {
                for lane in 0..8 {
                    let mut state = next[lane];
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
    pivco_ensure!(
        states.iter().all(|&s| s == BM_RANS_L),
        "Corrupt PIVCO byte-rANS terminal lane state"
    );

    // SAFETY: Every element in `0..nbytes` was written above across `0..n_stripes`.
    let init = unsafe { core::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), nbytes) };
    if (len & 7) != 0 && nbytes > 0 {
        init[nbytes - 1] &= (1u8 << (len & 7)) - 1;
    }
    Ok(init)
}

/// Validated sparse minority-index list (`count <= len`, `count * 64 <= len`, strictly increasing
/// indices `< len`).
fn parse_sparse<'a>(
    wire: &'a [u8],
    cursor: &mut usize,
    len: usize,
    trace: &mut impl Trace,
) -> Result<&'a [u8]> {
    let pad = *cursor & 1;
    pivco_ensure!(
        *cursor + pad + 2 <= wire.len(),
        "Truncated PIVCO sparse count"
    );
    if pad != 0 {
        trace.field(*cursor, *cursor + pad, Field::SparsePad);
    }
    *cursor += pad;
    let count = u16::from_le_bytes([wire[*cursor], wire[*cursor + 1]]);
    trace.field(*cursor, *cursor + 2, Field::SparseCount(count));
    let count = usize::from(count);
    *cursor += 2;
    pivco_ensure!(
        count <= len
            && count
                .checked_mul(BM_SPARSE_MAX_RATIO_INV)
                .is_some_and(|v| v <= len),
        "Invalid PIVCO sparse index count {count} for length {len}"
    );
    let byte_len = count * 2;
    pivco_ensure!(
        *cursor + byte_len <= wire.len(),
        "Truncated PIVCO sparse indices"
    );
    let idx_bytes = &wire[*cursor..*cursor + byte_len];
    *cursor += byte_len;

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
    }
    trace.field(*cursor - byte_len, *cursor, Field::SparsePositions);
    Ok(idx_bytes)
}

#[expect(clippy::too_many_arguments)]
fn decode_rans_marker_into<'s>(
    xor_flip: bool,
    table: u8,
    wire: &[u8],
    cursor: &mut usize,
    len: usize,
    nbytes: usize,
    scratch: &'s mut [MaybeUninit<u8>],
    trace: &mut impl Trace,
) -> Result<&'s [u8]> {
    let table_idx = usize::from(table);
    let marker_pos = *cursor - 1;
    let states_pos = (marker_pos + 6) & !3;
    let coded_len_pos = states_pos - 2;
    pivco_ensure!(states_pos <= wire.len(), "Truncated PIVCO byte-rANS header");
    if coded_len_pos > *cursor {
        trace.field(*cursor, coded_len_pos, Field::RansPad);
    }
    *cursor = coded_len_pos;
    let c_len = u16::from_le_bytes([wire[*cursor], wire[*cursor + 1]]);
    trace.field(*cursor, *cursor + 2, Field::RansCodedLen(c_len));
    let c_len = usize::from(c_len);
    *cursor += 2;
    debug_assert_eq!(*cursor, states_pos);
    pivco_ensure!(
        c_len >= BM_RANS_STATE_BYTES
            && (c_len - BM_RANS_STATE_BYTES).is_multiple_of(2)
            && *cursor + c_len <= wire.len(),
        "Invalid PIVCO byte-rANS payload length {c_len}"
    );
    let payload = &wire[*cursor..*cursor + c_len];
    trace.field(*cursor, *cursor + BM_RANS_STATE_BYTES, Field::RansStates);
    trace.field(
        *cursor + BM_RANS_STATE_BYTES,
        *cursor + c_len,
        Field::RansWords,
    );
    *cursor += c_len;
    let init = decode_static_byte_rans(payload, len, xor_flip, table_idx, &mut scratch[..nbytes])?;
    Ok(init)
}

/// Unified validated node-bitmap representation shared by full block decode, top-down `scalar_at`,
/// weighted prefix sums, and spine predicate pushdown.
///
/// Every variant enforces the same wire invariants (`parse_sparse` strict monotonicity/bounds,
/// rANS reserved bits & terminal state checks), so all decode paths agree unconditionally.
pub(crate) enum NodeBitmap<'a> {
    AllZero,
    AllOne,
    Raw(&'a [u8]),
    /// Validated strictly increasing `u16` little-endian minority indices `< len`
    /// (`invert == false` => `SparseOne`, `true` => `SparseZero`).
    Sparse {
        idx_bytes: &'a [u8],
        invert: bool,
    },
    /// Decoded into the first `ceil(len/8)` bytes of the caller's scratch buffer (`StaticByteRans`).
    Scratch,
}

/// Dense byte-slice view of a [`NodeBitmap`] after optional scatter of `Sparse` into `scratch`.
pub(crate) enum DenseBitmap<'a> {
    AllZero,
    AllOne,
    Bytes(&'a [u8]),
}

impl<'a> NodeBitmap<'a> {
    /// Parses one serialized node bitmap of `len` bits from `wire[*cursor..]`, advancing `*cursor`.
    ///
    /// `scratch` is ONLY written (without pre-zeroing) when a `StaticByteRans` marker is encountered.
    pub(crate) fn read(
        wire: &'a [u8],
        cursor: &mut usize,
        len: usize,
        scratch: &mut [MaybeUninit<u8>],
    ) -> Result<Self> {
        Self::read_traced(wire, cursor, len, scratch, &mut ())
    }

    /// [`Self::read`], reporting the marker and each field after it to `trace`.
    pub(crate) fn read_traced(
        wire: &'a [u8],
        cursor: &mut usize,
        len: usize,
        scratch: &mut [MaybeUninit<u8>],
        trace: &mut impl Trace,
    ) -> Result<Self> {
        pivco_ensure!(*cursor < wire.len(), "Truncated PIVCO node bitmap marker");
        let marker = BitmapMarker::from_byte(wire[*cursor])?;
        trace.field(*cursor, *cursor + 1, Field::BitmapMarker(marker));
        *cursor += 1;
        let nbytes = len.div_ceil(8);

        match marker {
            BitmapMarker::AllZero => Ok(Self::AllZero),
            BitmapMarker::AllOne => Ok(Self::AllOne),
            BitmapMarker::Raw => {
                pivco_ensure!(
                    *cursor + nbytes <= wire.len(),
                    "Truncated PIVCO raw bitmap ({nbytes} bytes)"
                );
                let slice = &wire[*cursor..*cursor + nbytes];
                trace.field(*cursor, *cursor + nbytes, Field::RawBitmap);
                *cursor += nbytes;
                Ok(Self::Raw(slice))
            }
            sparse @ (BitmapMarker::SparseOnes | BitmapMarker::SparseZeros) => {
                let idx_bytes = parse_sparse(wire, cursor, len, trace)?;
                Ok(Self::Sparse {
                    idx_bytes,
                    invert: sparse == BitmapMarker::SparseZeros,
                })
            }
            BitmapMarker::Rans { flip, table } => {
                pivco_ensure!(
                    scratch.len() >= nbytes,
                    "PIVCO bitmap scratch too small ({} < {nbytes})",
                    scratch.len()
                );
                decode_rans_marker_into(flip, table, wire, cursor, len, nbytes, scratch, trace)?;
                Ok(Self::Scratch)
            }
        }
    }

    /// Returns the bit at `pos` (`< len`), the count of 1-bits in `0..pos` (`rank1(pos)`), and
    /// the total count of 1-bits in `0..len` (`count1()`).
    /// # Safety
    ///
    /// When `self` is [`Self::Scratch`], `scratch[..len.div_ceil(8)]` must have been initialized
    /// by [`Self::read`].
    #[inline]
    pub(crate) unsafe fn bit_and_ranks(
        &self,
        scratch: &[MaybeUninit<u8>],
        len: usize,
        pos: usize,
    ) -> (bool, usize, usize) {
        debug_assert!(pos < len);
        match *self {
            Self::AllZero => (false, 0, 0),
            Self::AllOne => (true, pos, len),
            Self::Raw(bm) => {
                let bit = ((bm[pos >> 3] >> (pos & 7)) & 1) != 0;
                (bit, popcount_bits(bm, pos), popcount_bits(bm, len))
            }
            Self::Sparse { idx_bytes, invert } => {
                let minor_total = idx_bytes.len() / 2;
                let mut minor_before = 0usize;
                let mut is_minor = false;
                for &[lo, hi] in idx_bytes.as_chunks::<2>().0 {
                    let idx = usize::from(u16::from_le_bytes([lo, hi]));
                    match idx.cmp(&pos) {
                        core::cmp::Ordering::Less => minor_before += 1,
                        core::cmp::Ordering::Equal => {
                            is_minor = true;
                            break;
                        }
                        core::cmp::Ordering::Greater => break,
                    }
                }
                let bit = is_minor ^ invert;
                let ones_before = if invert {
                    pos - minor_before
                } else {
                    minor_before
                };
                let total_ones = if invert {
                    len - minor_total
                } else {
                    minor_total
                };
                (bit, ones_before, total_ones)
            }
            Self::Scratch => {
                // SAFETY: Caller guarantees `scratch[..len.div_ceil(8)]` was initialized by `Self::read`.
                let bm = unsafe { scratch_as_init(scratch, len.div_ceil(8)) };
                let bit = ((bm[pos >> 3] >> (pos & 7)) & 1) != 0;
                (bit, popcount_bits(bm, pos), popcount_bits(bm, len))
            }
        }
    }

    /// Returns `(rank1(prefix_len), count1(len))` where `prefix_len <= len`.
    ///
    /// # Safety
    ///
    /// When `self` is [`Self::Scratch`], `scratch[..len.div_ceil(8)]` must have been initialized
    /// by [`Self::read`].
    #[inline]
    pub(crate) unsafe fn rank1_and_count1(
        &self,
        scratch: &[MaybeUninit<u8>],
        len: usize,
        prefix_len: usize,
    ) -> (usize, usize) {
        debug_assert!(prefix_len <= len);
        match *self {
            Self::AllZero => (0, 0),
            Self::AllOne => (prefix_len, len),
            Self::Raw(bm) => (popcount_bits(bm, prefix_len), popcount_bits(bm, len)),
            Self::Sparse { idx_bytes, invert } => {
                let minor_total = idx_bytes.len() / 2;
                let mut minor_before = 0usize;
                for &[lo, hi] in idx_bytes.as_chunks::<2>().0 {
                    let idx = usize::from(u16::from_le_bytes([lo, hi]));
                    if idx < prefix_len {
                        minor_before += 1;
                    } else {
                        break;
                    }
                }
                if invert {
                    (prefix_len - minor_before, len - minor_total)
                } else {
                    (minor_before, minor_total)
                }
            }
            Self::Scratch => {
                // SAFETY: Caller guarantees `scratch[..len.div_ceil(8)]` was initialized by `Self::read`.
                let bm = unsafe { scratch_as_init(scratch, len.div_ceil(8)) };
                (popcount_bits(bm, prefix_len), popcount_bits(bm, len))
            }
        }
    }

    /// Materializes `Sparse` bitmaps into `scratch[..ceil(len/8)]` for dense SIMD merge kernels,
    /// returning a zero-copy slice for `Raw` and the initialized scratch slice for `Sparse`/`Scratch`.
    ///
    /// # Safety
    ///
    /// When `self` is [`Self::Scratch`], `scratch[..len.div_ceil(8)]` must have been initialized
    /// by [`Self::read`].
    #[inline]
    pub(crate) unsafe fn into_dense<'s>(
        self,
        scratch: &'s mut [MaybeUninit<u8>],
        len: usize,
    ) -> DenseBitmap<'s>
    where
        'a: 's,
    {
        let nbytes = len.div_ceil(8);
        match self {
            Self::AllZero => DenseBitmap::AllZero,
            Self::AllOne => DenseBitmap::AllOne,
            Self::Raw(slice) => DenseBitmap::Bytes(slice),
            Self::Sparse { idx_bytes, invert } => {
                let fill = if invert { 0xFFu8 } else { 0x00u8 };
                for slot in &mut scratch[..nbytes] {
                    slot.write(fill);
                }
                // SAFETY: Every byte in `scratch[..nbytes]` was initialized above.
                let dense = unsafe {
                    core::slice::from_raw_parts_mut(scratch.as_mut_ptr().cast::<u8>(), nbytes)
                };
                for &[lo, hi] in idx_bytes.as_chunks::<2>().0 {
                    let pos = usize::from(u16::from_le_bytes([lo, hi]));
                    debug_assert!(pos < len);
                    if invert {
                        dense[pos >> 3] &= !(1u8 << (pos & 7));
                    } else {
                        dense[pos >> 3] |= 1u8 << (pos & 7);
                    }
                }
                if invert && (len & 7) != 0 && nbytes > 0 {
                    dense[nbytes - 1] &= (1u8 << (len & 7)) - 1;
                }
                DenseBitmap::Bytes(dense)
            }
            // SAFETY: Caller guarantees `scratch[..nbytes]` was initialized by `Self::read`.
            Self::Scratch => DenseBitmap::Bytes(unsafe { scratch_as_init(scratch, nbytes) }),
        }
    }
}

/// Returns `&scratch[..nbytes]` as an initialized byte slice after `NodeBitmap::Scratch` was decoded.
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
