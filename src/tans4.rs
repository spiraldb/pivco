// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! General-purpose 256-symbol 4-state tANS / FSE (`L = 1024`, 4 KiB L1D table).
//!
//! Complements `pivco`'s wavelet-tree byte codec (`PH`/`PHA`) for **small blocks (`<= 512 B`)**
//! and **heavily skewed multi-symbol streams** where a hoisted table avoids per-block wavelet-tree
//! node headers and tree-walk overhead:
//! - **Hoisted-block API** ([`encode_block`], [`decode_block`]): caller-owned `block_len` and
//!   output slice (zero allocation, zero per-seek table rebuild), matching [`crate::ByteEncoder`] /
//!   [`crate::ByteDecoder`].
//! - **Streaming API** ([`encode_stream`], [`decode_stream_into`], [`decode_stream`]):
//!   self-describing chunks with cross-chunk `REPEAT` table reuse.
//! - **Dual framing** using the same `TansSymEnc { delta_nb_bits, delta_find_state }` + packed
//!   `u32` decode-table layout as `bitmap_rans`:
//!   - **Compact 6-byte framing (`n < 512`, tags `4`/`5`)**: single reversed bitstream with
//!     `4 × 10-bit` states + 1 sentinel bit (`6 B` overhead, zero temp allocations, branchless
//!     decode loop).
//!   - **4-independent-bitstream framing (`n >= 512`, tags `2`/`3`)**: 4 lane bitstreams with
//!     hoisted bounds checks and reusable [`TansEncScratch`].

use alloc::vec::Vec;

use crate::Error;
use crate::Result;

/// Table log2 size (`10` => `1024` entries × 4 bytes = 4 KiB, L1D-resident).
pub const TABLE_LOG: u32 = 10;
/// Number of states in a [`TansTable`].
pub const TABLE_SIZE: usize = 1 << TABLE_LOG;
const TABLE_MASK: usize = TABLE_SIZE - 1;
/// Classic FSE coprime spread step: `(TABLE_SIZE >> 1) + (TABLE_SIZE >> 3) + 3 = 643`.
const SPREAD_STEP: usize = (TABLE_SIZE >> 1) + (TABLE_SIZE >> 3) + 3;
/// Threshold below which compact 6-byte single-bitstream framing (`tags 4/5`) is used instead of
/// 4 independent bitstreams (`tags 2/3`).
const COMPACT_THRESHOLD: usize = 512;
/// Minimum coded bytes for compact 6-byte framing (`4 × 10-bit states + 1 sentinel = 41 bits => 6 B`).
const COMPACT_MIN_BYTES: usize = 6;

const TAG_RAW: u8 = 0;
const TAG_RLE: u8 = 1;
const TAG_4WAY_FRESH: u8 = 2;
const TAG_4WAY_REUSE: u8 = 3;
const TAG_COMPACT_FRESH: u8 = 4;
const TAG_COMPACT_REUSE: u8 = 5;

#[derive(Clone, Copy, Default)]
struct TansSymEnc {
    delta_nb_bits: u32,
    delta_find_state: i16,
}

/// Fast `no_std`-compatible integer approximation of `log2(x)` scaled by 256 (`Q8` fixed point).
#[inline]
fn log2_q8(x: u32) -> u32 {
    if x <= 1 {
        return 0;
    }
    let ilog = 31 - x.leading_zeros();
    let frac = if ilog >= 8 {
        (x >> (ilog - 8)) & 0xFF
    } else {
        (x << (8 - ilog)) & 0xFF
    };
    (ilog << 8) + frac
}

/// Reusable encoder scratch buffers for 4-independent-bitstream encoding (zero per-call allocs).
#[derive(Default)]
pub struct TansEncScratch {
    b0: Vec<u8>,
    b1: Vec<u8>,
    b2: Vec<u8>,
    b3: Vec<u8>,
}

impl TansEncScratch {
    /// Creates an empty reusable encoder scratch buffer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Reusable 10-bit 4-state tANS table (4 KiB packed `u32` decode table, 100% L1D-resident).
#[derive(Clone)]
pub struct TansTable {
    counts: [u16; 256],
    sym: [TansSymEnc; 256],
    state_table: [u16; TABLE_SIZE],
    /// Packed `sym | (nb_bits << 8) | (new_base << 16)`.
    dec: [u32; TABLE_SIZE],
    valid: bool,
}

impl Default for TansTable {
    fn default() -> Self {
        Self::new()
    }
}

impl TansTable {
    /// Creates an empty, uninitialized table.
    #[must_use]
    pub fn new() -> Self {
        Self {
            counts: [0u16; 256],
            sym: [TansSymEnc::default(); 256],
            state_table: [0u16; TABLE_SIZE],
            dec: [0u32; TABLE_SIZE],
            valid: false,
        }
    }

    /// Returns `true` if this table has been initialized with valid normalized counts.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.valid
    }

    /// Marks this table invalid (e.g., at a frame boundary).
    pub fn invalidate(&mut self) {
        self.valid = false;
    }

    /// Returns the normalized symbol frequencies (summing to [`TABLE_SIZE`] when valid).
    #[must_use]
    pub fn counts(&self) -> &[u16; 256] {
        &self.counts
    }

    /// Returns `true` if every byte in `data` has a non-zero count in this table.
    #[inline]
    #[must_use]
    pub fn covers(&self, data: &[u8]) -> bool {
        self.valid && data.iter().all(|&b| self.counts[usize::from(b)] > 0)
    }

    /// Estimates the bit cost (in `Q8` fixed point, i.e. bits × 256) of encoding `hist` with this
    /// table. Returns `None` if this table is invalid or omits any active symbol in `hist`.
    #[must_use]
    pub fn est_bits_q8_for(&self, hist: &[u32; 256]) -> Option<u64> {
        if !self.valid {
            return None;
        }
        let table_log_q8 = u64::from(TABLE_LOG << 8);
        let mut bits_q8 = 0u64;
        for s in 0..256 {
            let h = hist[s];
            if h > 0 {
                let c = self.counts[s];
                if c == 0 {
                    return None;
                }
                let cost = table_log_q8.saturating_sub(u64::from(log2_q8(u32::from(c))));
                bits_q8 = bits_q8.saturating_add(u64::from(h) * cost);
            }
        }
        Some(bits_q8)
    }

    /// Builds encode and decode tables from normalized `counts`.
    ///
    /// Returns an error if the counts do not sum to [`TABLE_SIZE`] or if fewer than 2 symbols are
    /// active (single-symbol data must use RLE).
    pub fn build_from_counts(&mut self, counts: [u16; 256]) -> Result<()> {
        let mut sum = 0usize;
        let mut active = 0usize;
        for &c in &counts {
            let cu = usize::from(c);
            if cu >= TABLE_SIZE {
                return Err(Error::new(
                    "tans symbol count must be strictly less than TABLE_SIZE",
                ));
            }
            if cu > 0 {
                active += 1;
                sum += cu;
            }
        }
        if sum != TABLE_SIZE || active < 2 {
            return Err(Error::new(
                "tans normalized counts must have >= 2 symbols summing to TABLE_SIZE",
            ));
        }
        self.counts = counts;

        let mut table_sym = [0u8; TABLE_SIZE];
        let mut pos = 0usize;
        for s in 0..256 {
            let c = usize::from(counts[s]);
            for _ in 0..c {
                table_sym[pos] = s as u8;
                pos = (pos + SPREAD_STEP) & TABLE_MASK;
            }
        }

        // Packed decode table: `sym | (nb_bits << 8) | (new_base << 16)`.
        let mut next_occ = counts;
        for i in 0..TABLE_SIZE {
            let s = usize::from(table_sym[i]);
            let x = u32::from(next_occ[s]);
            next_occ[s] += 1;
            let nb_bits = TABLE_LOG - x.ilog2();
            let new_base = (x << nb_bits) - (TABLE_SIZE as u32);
            self.dec[i] = u32::from(table_sym[i]) | (nb_bits << 8) | (new_base << 16);
        }

        // Classic FSE `state_table` + `TansSymEnc { delta_nb_bits, delta_find_state }`.
        let mut cumul_cur = [0usize; 256];
        let mut c_acc = 0usize;
        for s in 0..256 {
            cumul_cur[s] = c_acc;
            c_acc += usize::from(counts[s]);
        }
        for (u, &sym) in table_sym.iter().enumerate() {
            let s = usize::from(sym);
            self.state_table[cumul_cur[s]] = (TABLE_SIZE + u) as u16;
            cumul_cur[s] += 1;
        }

        let mut sym_cum = 0i32;
        for s in 0..256 {
            let f = u32::from(counts[s]);
            if f > 0 {
                // `1 <= f < TABLE_SIZE` => `max_bits_out >= 1` => `(max_bits_out << 16) >= 65536 > min_state_plus`.
                let max_bits_out = TABLE_LOG - f.ilog2();
                let min_state_plus = f << max_bits_out;
                self.sym[s] = TansSymEnc {
                    delta_nb_bits: (max_bits_out << 16) - min_state_plus,
                    delta_find_state: (sym_cum - f as i32) as i16,
                };
                sym_cum += f as i32;
            } else {
                self.sym[s] = TansSymEnc::default();
            }
        }

        self.valid = true;
        Ok(())
    }

    /// Builds a table from raw `data`. Returns `false` if `data` is empty or has at most 1 unique
    /// symbol (in which case raw/RLE encoding should be used).
    pub fn build_from_data(&mut self, data: &[u8]) -> bool {
        if data.is_empty() {
            self.valid = false;
            return false;
        }
        let mut hist = [0u32; 256];
        for &b in data {
            hist[usize::from(b)] += 1;
        }
        let active = hist.iter().filter(|&&h| h > 0).count();
        if active <= 1 {
            self.valid = false;
            return false;
        }
        self.build_from_hist(&hist, data.len());
        true
    }

    /// Normalizes `hist` (whose entries sum to `total > 0`, with at least 2 active symbols) to
    /// [`TABLE_SIZE`] and builds encode/decode tables.
    pub fn build_from_hist(&mut self, hist: &[u32; 256], total: usize) {
        let mut counts = [0u16; 256];
        let mut sum = 0i32;
        let mut max_sym = 0usize;
        let mut max_cnt = 0u16;
        let total_u64 = (total as u64).max(1);

        for s in 0..256 {
            let h = hist[s];
            if h > 0 {
                let scaled = ((u64::from(h) * (TABLE_SIZE as u64) + (total_u64 / 2)) / total_u64)
                    .clamp(1, (TABLE_SIZE - 1) as u64) as u16;
                counts[s] = scaled;
                sum += i32::from(scaled);
                if scaled > max_cnt {
                    max_cnt = scaled;
                    max_sym = s;
                }
            }
        }

        let mut diff = (TABLE_SIZE as i32) - sum;
        if diff > 0 {
            counts[max_sym] = (i32::from(counts[max_sym]) + diff) as u16;
        } else if diff < 0 {
            while diff < 0 {
                let mut best_s = 0usize;
                let mut best_c = 1u16;
                for s in 0..256 {
                    if counts[s] > best_c {
                        best_c = counts[s];
                        best_s = s;
                    }
                }
                let take = (-diff).min(i32::from(best_c - 1));
                counts[best_s] = (i32::from(counts[best_s]) - take) as u16;
                diff += take;
            }
        }

        if self.build_from_counts(counts).is_err() {
            self.valid = false;
        }
    }

    /// Serializes the normalized symbol counts in compact canonical varint form.
    pub fn write_header(&self, out: &mut Vec<u8>) {
        let active = self.counts.iter().filter(|&&c| c > 0).count();
        out.push((active & 0xFF) as u8);
        for s in 0..256 {
            let c = self.counts[s];
            if c > 0 {
                out.push(s as u8);
                if c < 128 {
                    out.push(c as u8);
                } else {
                    out.push(0x80 | ((c & 0x7F) as u8));
                    out.push((c >> 7) as u8);
                }
            }
        }
    }

    /// Parses a canonical header written by [`Self::write_header`], rebuilds the tables, and
    /// returns the number of header bytes consumed.
    pub fn read_header(&mut self, src: &[u8]) -> Result<usize> {
        let Some(&first) = src.first() else {
            return Err(Error::new("tans truncated header"));
        };
        let active = if first == 0 {
            256usize
        } else {
            usize::from(first)
        };
        if active < 2 {
            return Err(Error::new("tans header must have at least 2 symbols"));
        }
        let mut pos = 1usize;
        let mut counts = [0u16; 256];
        for _ in 0..active {
            if pos + 2 > src.len() {
                return Err(Error::new("tans truncated symbol entry"));
            }
            let s = usize::from(src[pos]);
            let b0 = src[pos + 1];
            pos += 2;
            let c = if (b0 & 0x80) == 0 {
                u16::from(b0)
            } else {
                if pos >= src.len() {
                    return Err(Error::new("tans truncated count high byte"));
                }
                let b1 = src[pos];
                pos += 1;
                if b1 == 0 {
                    return Err(Error::new("tans non-canonical count varint"));
                }
                u16::from(b0 & 0x7F) | (u16::from(b1) << 7)
            };
            if c == 0 || usize::from(c) >= TABLE_SIZE {
                return Err(Error::new("tans invalid symbol count"));
            }
            if counts[s] != 0 {
                return Err(Error::new("tans duplicate symbol in header"));
            }
            counts[s] = c;
        }
        self.build_from_counts(counts)?;
        Ok(pos)
    }
}

#[inline]
fn read_u16_le(src: &[u8], off: usize) -> Result<u16> {
    let bytes: [u8; 2] = src
        .get(off..off + 2)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| Error::new("tans truncated u16"))?;
    Ok(u16::from_le_bytes(bytes))
}

#[inline]
fn read_u32_le(src: &[u8], off: usize) -> Result<u32> {
    let bytes: [u8; 4] = src
        .get(off..off + 4)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| Error::new("tans truncated u32"))?;
    Ok(u32::from_le_bytes(bytes))
}

/// Compact 6-byte single-bitstream 4-state encoder: zero temporary allocations,
/// `4 × 10-bit states + 1 sentinel bit = 6 bytes` overhead.
fn encode_payload_compact(data: &[u8], table: &TansTable, out: &mut Vec<u8>) {
    let sym_enc = &table.sym;
    let state_tab = &table.state_table;
    let mut st = [TABLE_SIZE as u32; 4];
    let mut bit_buf = 0u64;
    let mut bit_cnt = 0u32;

    out.reserve(data.len() + 8);
    let mut i = data.len();
    while i > 0 {
        i -= 1;
        let lane = i & 3;
        let info = sym_enc[usize::from(data[i])];
        let cur = st[lane];
        let nb = (cur + info.delta_nb_bits) >> 16;
        let low = cur & ((1u32 << nb) - 1);
        bit_buf |= u64::from(low) << bit_cnt;
        bit_cnt += nb;
        let sub = (cur >> nb) as i32 + i32::from(info.delta_find_state);
        st[lane] = u32::from(state_tab[sub as usize]);
        if bit_cnt >= 32 {
            out.extend_from_slice(&(bit_buf as u32).to_le_bytes());
            bit_buf >>= 32;
            bit_cnt -= 32;
        }
    }

    // Push final states in reverse lane order (3, 2, 1, 0) + 1 sentinel bit.
    for lane in (0..4).rev() {
        let s = st[lane] - (TABLE_SIZE as u32);
        bit_buf |= u64::from(s) << bit_cnt;
        bit_cnt += TABLE_LOG;
        if bit_cnt >= 32 {
            out.extend_from_slice(&(bit_buf as u32).to_le_bytes());
            bit_buf >>= 32;
            bit_cnt -= 32;
        }
    }
    bit_buf |= 1u64 << bit_cnt;
    bit_cnt += 1;
    while bit_cnt > 0 {
        out.push(bit_buf as u8);
        bit_buf >>= 8;
        bit_cnt = bit_cnt.saturating_sub(8);
    }
}

#[inline]
fn compact_refill_tail(payload: &[u8], byte_pos: &mut usize, bit_buf: &mut u64, bit_cnt: &mut u32) {
    while *bit_cnt <= 56 && *byte_pos > 0 {
        *byte_pos -= 1;
        *bit_buf |= u64::from(payload[*byte_pos]) << (56 - *bit_cnt);
        *bit_cnt += 8;
    }
}

/// Branchless read of `nb` (`0..=10`) bits from the MSB end of `bit_buf`.
#[inline]
fn compact_read_bits_unchecked(bit_buf: &mut u64, nb: u32) -> usize {
    let val = ((*bit_buf >> 1) >> (63 - nb)) as usize;
    *bit_buf <<= nb;
    val
}

#[inline]
fn compact_read_bits_checked(bit_buf: &mut u64, bit_cnt: &mut u32, nb: u32) -> Result<usize> {
    if *bit_cnt < nb {
        return Err(Error::new("tans compact bitstream underflow"));
    }
    let val = compact_read_bits_unchecked(bit_buf, nb);
    *bit_cnt -= nb;
    Ok(val)
}

#[allow(clippy::similar_names)]
fn decode_payload_compact(payload: &[u8], table: &TansTable, out: &mut [u8]) -> Result<()> {
    let n = out.len();
    if payload.len() < COMPACT_MIN_BYTES {
        return Err(Error::new("tans compact payload too short"));
    }
    let last = *payload
        .last()
        .ok_or_else(|| Error::new("tans empty compact payload"))?;
    if last == 0 {
        return Err(Error::new("tans missing sentinel bit"));
    }

    // Locate sentinel bit in the last byte and initialize backward MSB-first bit buffer.
    let sentinel_bit = 7 - last.leading_zeros();
    let mut byte_pos = payload.len() - 1;
    let mut bit_buf = if sentinel_bit > 0 {
        u64::from(last & ((1u8 << sentinel_bit) - 1)) << (64 - sentinel_bit)
    } else {
        0u64
    };
    let mut bit_cnt = sentinel_bit;
    compact_refill_tail(payload, &mut byte_pos, &mut bit_buf, &mut bit_cnt);

    let mut s0 = compact_read_bits_checked(&mut bit_buf, &mut bit_cnt, TABLE_LOG)?;
    let mut s1 = compact_read_bits_checked(&mut bit_buf, &mut bit_cnt, TABLE_LOG)?;
    let mut s2 = compact_read_bits_checked(&mut bit_buf, &mut bit_cnt, TABLE_LOG)?;
    let mut s3 = compact_read_bits_checked(&mut bit_buf, &mut bit_cnt, TABLE_LOG)?;

    let dec = &table.dec;
    let aligned = n & !3;
    let mut i = 0usize;

    // Fast branchless loop while >= 8 input bytes remain: after refill `bit_cnt` is in `57..=64`,
    // which is guaranteed >= `4 * TABLE_LOG = 40`, so all 4 symbol reads need zero branches.
    while i < aligned && byte_pos >= 8 {
        let empty_bits = (64 - bit_cnt) & !7;
        let Ok(arr) = payload[byte_pos - 8..byte_pos].try_into() else {
            break;
        };
        let word = u64::from_le_bytes(arr);
        let mask = !(!0u64 >> empty_bits);
        bit_buf |= ((word & mask) >> 1) >> (bit_cnt - 1);
        bit_cnt += empty_bits;
        byte_pos -= (empty_bits >> 3) as usize;

        let e0 = dec[s0];
        let e1 = dec[s1];
        let e2 = dec[s2];
        let e3 = dec[s3];

        let nb0 = (e0 >> 8) & 0xFF;
        let nb1 = (e1 >> 8) & 0xFF;
        let nb2 = (e2 >> 8) & 0xFF;
        let nb3 = (e3 >> 8) & 0xFF;

        let b0 = compact_read_bits_unchecked(&mut bit_buf, nb0);
        let b1 = compact_read_bits_unchecked(&mut bit_buf, nb1);
        let b2 = compact_read_bits_unchecked(&mut bit_buf, nb2);
        let b3 = compact_read_bits_unchecked(&mut bit_buf, nb3);
        bit_cnt -= nb0 + nb1 + nb2 + nb3;

        s0 = (e0 >> 16) as usize + b0;
        s1 = (e1 >> 16) as usize + b1;
        s2 = (e2 >> 16) as usize + b2;
        s3 = (e3 >> 16) as usize + b3;

        out[i] = e0 as u8;
        out[i + 1] = e1 as u8;
        out[i + 2] = e2 as u8;
        out[i + 3] = e3 as u8;
        i += 4;
    }

    // Checked tail when < 8 input bytes remain.
    while i < aligned {
        compact_refill_tail(payload, &mut byte_pos, &mut bit_buf, &mut bit_cnt);
        let e0 = dec[s0];
        let e1 = dec[s1];
        let e2 = dec[s2];
        let e3 = dec[s3];

        let b0 = compact_read_bits_checked(&mut bit_buf, &mut bit_cnt, (e0 >> 8) & 0xFF)?;
        let b1 = compact_read_bits_checked(&mut bit_buf, &mut bit_cnt, (e1 >> 8) & 0xFF)?;
        let b2 = compact_read_bits_checked(&mut bit_buf, &mut bit_cnt, (e2 >> 8) & 0xFF)?;
        let b3 = compact_read_bits_checked(&mut bit_buf, &mut bit_cnt, (e3 >> 8) & 0xFF)?;

        s0 = (e0 >> 16) as usize + b0;
        s1 = (e1 >> 16) as usize + b1;
        s2 = (e2 >> 16) as usize + b2;
        s3 = (e3 >> 16) as usize + b3;

        out[i] = e0 as u8;
        out[i + 1] = e1 as u8;
        out[i + 2] = e2 as u8;
        out[i + 3] = e3 as u8;
        i += 4;
    }

    let mut st = [s0, s1, s2, s3];
    for (offset, dst_byte) in out[aligned..].iter_mut().enumerate() {
        compact_refill_tail(payload, &mut byte_pos, &mut bit_buf, &mut bit_cnt);
        let lane = (aligned + offset) & 3;
        let e = dec[st[lane]];
        let b = compact_read_bits_checked(&mut bit_buf, &mut bit_cnt, (e >> 8) & 0xFF)?;
        st[lane] = (e >> 16) as usize + b;
        *dst_byte = e as u8;
    }

    if byte_pos != 0 || bit_cnt != 0 {
        return Err(Error::new("tans compact trailing bits not exhausted"));
    }
    Ok(())
}

#[inline]
fn enc_one_4way(
    sym: u8,
    state: &mut u32,
    sym_enc: &[TansSymEnc; 256],
    state_tab: &[u16; TABLE_SIZE],
    bit_acc: &mut u64,
    bit_cnt: &mut u32,
    out_bits: &mut Vec<u8>,
) {
    let info = sym_enc[usize::from(sym)];
    let cur = *state;
    let nb = (cur + info.delta_nb_bits) >> 16;
    let low = u64::from(cur & ((1u32 << nb) - 1));
    *bit_acc = (*bit_acc << nb) | low;
    *bit_cnt += nb;
    while *bit_cnt >= 8 {
        *bit_cnt -= 8;
        out_bits.push((*bit_acc >> *bit_cnt) as u8);
    }
    let sub = (cur >> nb) as i32 + i32::from(info.delta_find_state);
    *state = u32::from(state_tab[sub as usize]);
}

fn encode_payload_4way(
    data: &[u8],
    table: &TansTable,
    scratch: &mut TansEncScratch,
    out: &mut Vec<u8>,
) {
    let n = data.len();
    scratch.b0.clear();
    scratch.b1.clear();
    scratch.b2.clear();
    scratch.b3.clear();
    let cap_per_lane = n / 4 + 16;
    if scratch.b0.capacity() < cap_per_lane {
        scratch.b0.reserve(cap_per_lane);
        scratch.b1.reserve(cap_per_lane);
        scratch.b2.reserve(cap_per_lane);
        scratch.b3.reserve(cap_per_lane);
    }

    let mut s = [TABLE_SIZE as u32; 4];
    let mut acc = [0u64; 4];
    let mut cnt = [0u32; 4];

    let sym_enc = &table.sym;
    let state_tab = &table.state_table;

    let aligned = n & !3;
    for i in (aligned..n).rev() {
        let lane = i & 3;
        let buf = match lane {
            0 => &mut scratch.b0,
            1 => &mut scratch.b1,
            2 => &mut scratch.b2,
            _ => &mut scratch.b3,
        };
        enc_one_4way(
            data[i],
            &mut s[lane],
            sym_enc,
            state_tab,
            &mut acc[lane],
            &mut cnt[lane],
            buf,
        );
    }

    let mut i = aligned;
    while i >= 4 {
        i -= 4;
        enc_one_4way(
            data[i],
            &mut s[0],
            sym_enc,
            state_tab,
            &mut acc[0],
            &mut cnt[0],
            &mut scratch.b0,
        );
        enc_one_4way(
            data[i + 1],
            &mut s[1],
            sym_enc,
            state_tab,
            &mut acc[1],
            &mut cnt[1],
            &mut scratch.b1,
        );
        enc_one_4way(
            data[i + 2],
            &mut s[2],
            sym_enc,
            state_tab,
            &mut acc[2],
            &mut cnt[2],
            &mut scratch.b2,
        );
        enc_one_4way(
            data[i + 3],
            &mut s[3],
            sym_enc,
            state_tab,
            &mut acc[3],
            &mut cnt[3],
            &mut scratch.b3,
        );
    }

    let mut start_off = [0u8; 4];
    let bufs = [
        &mut scratch.b0,
        &mut scratch.b1,
        &mut scratch.b2,
        &mut scratch.b3,
    ];
    for lane in 0..4 {
        if cnt[lane] > 0 {
            let sh = 8 - cnt[lane];
            bufs[lane].push(((acc[lane] & ((1u64 << cnt[lane]) - 1)) << sh) as u8);
            start_off[lane] = sh as u8;
        }
        bufs[lane].reverse();
    }

    for &st in &s {
        out.extend_from_slice(&((st - TABLE_SIZE as u32) as u16).to_le_bytes());
    }
    out.extend_from_slice(&start_off);
    out.extend_from_slice(&(scratch.b0.len() as u32).to_le_bytes());
    out.extend_from_slice(&(scratch.b1.len() as u32).to_le_bytes());
    out.extend_from_slice(&(scratch.b2.len() as u32).to_le_bytes());
    out.extend_from_slice(&(scratch.b3.len() as u32).to_le_bytes());
    out.extend_from_slice(&scratch.b0);
    out.extend_from_slice(&scratch.b1);
    out.extend_from_slice(&scratch.b2);
    out.extend_from_slice(&scratch.b3);
    out.extend_from_slice(&[0u8; 8]);
}

/// Encodes a single block using a pre-built hoisted `table` (zero table header bytes and no
/// embedded block length — the caller supplies `out.len()` to [`decode_block`]).
///
/// Uses 6-byte compact framing (`tag = 5`) for `n < 512` and 4-independent-bitstream framing
/// (`tag = 3`) for `n >= 512`. Automatically falls back to RLE (`tag = 1`) or raw (`tag = 0`)
/// when smaller or when `data` contains a symbol absent from `table`.
pub fn encode_block(
    data: &[u8],
    table: &TansTable,
    scratch: &mut TansEncScratch,
    out: &mut Vec<u8>,
) {
    out.clear();
    let n = data.len();
    if n == 0 {
        out.push(TAG_RAW);
        return;
    }
    let first = data[0];
    if data.iter().all(|&b| b == first) {
        out.push(TAG_RLE);
        out.push(first);
        return;
    }
    if n < 16 || !table.covers(data) {
        out.push(TAG_RAW);
        out.extend_from_slice(data);
        return;
    }
    if n < COMPACT_THRESHOLD {
        out.push(TAG_COMPACT_REUSE);
        encode_payload_compact(data, table, out);
    } else {
        out.push(TAG_4WAY_REUSE);
        encode_payload_4way(data, table, scratch, out);
    }
    if out.len() > n {
        out.clear();
        out.push(TAG_RAW);
        out.extend_from_slice(data);
    }
}

/// Decodes a block written by [`encode_block`] into caller-sized `out` using an immutable hoisted
/// `&TansTable` (zero heap allocation, zero table mutation on random-access seeks).
pub fn decode_block(wire: &[u8], table: &TansTable, out: &mut [u8]) -> Result<()> {
    let Some(&tag) = wire.first() else {
        return Err(Error::new("tans empty hoisted block"));
    };
    let n = out.len();
    if n == 0 {
        return if tag == TAG_RAW && wire.len() == 1 {
            Ok(())
        } else {
            Err(Error::new("tans invalid empty block"))
        };
    }
    match tag {
        TAG_RAW => {
            let raw = wire
                .get(1..1 + n)
                .ok_or_else(|| Error::new("tans raw block length mismatch"))?;
            if wire.len() != 1 + n {
                return Err(Error::new("tans raw block trailing bytes"));
            }
            out.copy_from_slice(raw);
            Ok(())
        }
        TAG_RLE => {
            let &sym = wire
                .get(1)
                .ok_or_else(|| Error::new("tans truncated rle block"))?;
            if wire.len() != 2 {
                return Err(Error::new("tans rle block trailing bytes"));
            }
            out.fill(sym);
            Ok(())
        }
        TAG_4WAY_REUSE => {
            if !table.is_valid() {
                return Err(Error::new("tans hoisted table not valid"));
            }
            decode_payload_4way(&wire[1..], table, out)
        }
        TAG_COMPACT_REUSE => {
            if !table.is_valid() {
                return Err(Error::new("tans hoisted table not valid"));
            }
            decode_payload_compact(&wire[1..], table, out)
        }
        _ => Err(Error::new("tans invalid hoisted block tag")),
    }
}

/// Encodes `data` into `out` as a self-describing stream with cross-chunk table reuse.
///
/// Wire tags:
/// - `0`: raw uncompressed
/// - `1`: single-symbol RLE
/// - `2` / `3`: 4-independent-bitstream tANS (fresh / reused table, `n >= 512`)
/// - `4` / `5`: compact 6-byte single-bitstream tANS (fresh / reused table, `n < 512`)
pub fn encode_stream(
    data: &[u8],
    prev_table: &mut TansTable,
    scratch: &mut TansEncScratch,
    out: &mut Vec<u8>,
) {
    out.clear();
    let n = data.len();
    if n == 0 {
        out.push(TAG_RAW);
        out.extend_from_slice(&0u32.to_le_bytes());
        return;
    }
    if n < 16 {
        out.push(TAG_RAW);
        out.extend_from_slice(&(n as u32).to_le_bytes());
        out.extend_from_slice(data);
        return;
    }

    let mut hist = [0u32; 256];
    for &b in data {
        hist[usize::from(b)] += 1;
    }

    let mut active = 0usize;
    let mut only_sym = 0u8;
    for s in 0..256 {
        if hist[s] > 0 {
            active += 1;
            only_sym = s as u8;
        }
    }
    if active == 1 {
        out.push(TAG_RLE);
        out.extend_from_slice(&(n as u32).to_le_bytes());
        out.push(only_sym);
        return;
    }

    let table_log_q8 = u64::from(TABLE_LOG << 8);
    let total_u64 = (n as u64).max(1);
    let mut fresh_bits_q8 = 0u64;
    for s in 0..256 {
        let h = hist[s];
        if h > 0 {
            let scaled = ((u64::from(h) * (TABLE_SIZE as u64) + (total_u64 / 2)) / total_u64)
                .clamp(1, (TABLE_SIZE - 1) as u64) as u32;
            let cost = table_log_q8.saturating_sub(u64::from(log2_q8(scaled)));
            fresh_bits_q8 = fresh_bits_q8.saturating_add(u64::from(h) * cost);
        }
    }
    let header_est_q8 = (active as u64) * 18 * 256;
    let reuse = prev_table
        .est_bits_q8_for(&hist)
        .is_some_and(|prev_bits_q8| prev_bits_q8 <= fresh_bits_q8 + header_est_q8 + 64 * 256);

    if !reuse {
        prev_table.build_from_hist(&hist, n);
    }

    let compact = n < COMPACT_THRESHOLD;
    let tag = match (compact, reuse) {
        (false, false) => TAG_4WAY_FRESH,
        (false, true) => TAG_4WAY_REUSE,
        (true, false) => TAG_COMPACT_FRESH,
        (true, true) => TAG_COMPACT_REUSE,
    };
    out.push(tag);
    out.extend_from_slice(&(n as u32).to_le_bytes());
    if !reuse {
        prev_table.write_header(out);
    }
    if compact {
        encode_payload_compact(data, prev_table, out);
    } else {
        encode_payload_4way(data, prev_table, scratch, out);
    }

    if out.len() >= n + 5 {
        out.clear();
        out.push(TAG_RAW);
        out.extend_from_slice(&(n as u32).to_le_bytes());
        out.extend_from_slice(data);
    }
}

/// Returns the decoded byte length recorded in a stream header written by [`encode_stream`].
pub fn decoded_stream_len(wire: &[u8]) -> Result<usize> {
    if wire.len() < 5 {
        return Err(Error::new("tans truncated stream"));
    }
    Ok(read_u32_le(wire, 1)? as usize)
}

/// Decodes a stream written by [`encode_stream`] into caller-provided `out[..n]` without
/// allocating, returning the decoded byte length `n`.
pub fn decode_stream_into(
    wire: &[u8],
    prev_table: &mut TansTable,
    out: &mut [u8],
) -> Result<usize> {
    let n = decoded_stream_len(wire)?;
    if n > out.len() {
        return Err(Error::new("tans output buffer too small"));
    }
    let tag = wire[0];
    if n == 0 {
        return if tag == TAG_RAW && wire.len() == 5 {
            Ok(0)
        } else {
            Err(Error::new("tans invalid empty stream"))
        };
    }

    let dst = &mut out[..n];
    match tag {
        TAG_RAW => {
            let raw = wire
                .get(5..5 + n)
                .ok_or_else(|| Error::new("tans raw slice out of bounds"))?;
            if wire.len() != 5 + n {
                return Err(Error::new("tans raw stream trailing bytes"));
            }
            dst.copy_from_slice(raw);
            Ok(n)
        }
        TAG_RLE => {
            let &sym = wire
                .get(5)
                .ok_or_else(|| Error::new("tans rle symbol out of bounds"))?;
            if wire.len() != 6 {
                return Err(Error::new("tans rle stream trailing bytes"));
            }
            dst.fill(sym);
            Ok(n)
        }
        TAG_4WAY_FRESH | TAG_4WAY_REUSE => {
            let mut pos = 5usize;
            if tag == TAG_4WAY_FRESH {
                pos += prev_table.read_header(&wire[pos..])?;
            } else if !prev_table.is_valid() {
                return Err(Error::new("tans repeat without prior table"));
            }
            decode_payload_4way(&wire[pos..], prev_table, dst)?;
            Ok(n)
        }
        TAG_COMPACT_FRESH | TAG_COMPACT_REUSE => {
            let mut pos = 5usize;
            if tag == TAG_COMPACT_FRESH {
                pos += prev_table.read_header(&wire[pos..])?;
            } else if !prev_table.is_valid() {
                return Err(Error::new("tans compact repeat without prior table"));
            }
            decode_payload_compact(&wire[pos..], prev_table, dst)?;
            Ok(n)
        }
        _ => Err(Error::new("tans unknown stream tag")),
    }
}

/// Decodes a stream written by [`encode_stream`] into `out`, resizing `out` to the decoded length.
///
/// For untrusted inputs with arbitrary declared lengths, check [`decoded_stream_len`] and use
/// [`decode_stream_into`] with a bounded buffer.
pub fn decode_stream(wire: &[u8], prev_table: &mut TansTable, out: &mut Vec<u8>) -> Result<usize> {
    let n = decoded_stream_len(wire)?;
    let tag = wire[0];
    match tag {
        TAG_RAW if wire.len() != 5usize.saturating_add(n) => {
            return Err(Error::new("tans raw stream length mismatch"));
        }
        TAG_RLE if wire.len() != 6 => {
            return Err(Error::new("tans rle stream length mismatch"));
        }
        TAG_RAW | TAG_RLE | TAG_4WAY_FRESH | TAG_4WAY_REUSE | TAG_COMPACT_FRESH
        | TAG_COMPACT_REUSE => {}
        _ => return Err(Error::new("tans unknown stream tag")),
    }
    out.clear();
    out.resize(n, 0u8);
    decode_stream_into(wire, prev_table, out)
}

#[inline]
#[allow(clippy::similar_names, clippy::too_many_arguments)]
unsafe fn step_4way(
    tbl: *const u32,
    p0: *const u8,
    p1: *const u8,
    p2: *const u8,
    p3: *const u8,
    s0: &mut usize,
    s1: &mut usize,
    s2: &mut usize,
    s3: &mut usize,
    bp0: &mut usize,
    bp1: &mut usize,
    bp2: &mut usize,
    bp3: &mut usize,
    dst: *mut u8,
) {
    // SAFETY: caller guarantees `s0..s3 < TABLE_SIZE`, `bp_k <= lim_k` with 8 bytes of slack at
    // the end of the 4-stream payload, and `dst` has at least 4 writable bytes.
    unsafe {
        let e0 = *tbl.add(*s0);
        let e1 = *tbl.add(*s1);
        let e2 = *tbl.add(*s2);
        let e3 = *tbl.add(*s3);

        let w0 =
            u64::from_le(core::ptr::read_unaligned(p0.add(*bp0 >> 3).cast::<u64>())) >> (*bp0 & 7);
        let w1 =
            u64::from_le(core::ptr::read_unaligned(p1.add(*bp1 >> 3).cast::<u64>())) >> (*bp1 & 7);
        let w2 =
            u64::from_le(core::ptr::read_unaligned(p2.add(*bp2 >> 3).cast::<u64>())) >> (*bp2 & 7);
        let w3 =
            u64::from_le(core::ptr::read_unaligned(p3.add(*bp3 >> 3).cast::<u64>())) >> (*bp3 & 7);

        let nb0 = ((e0 >> 8) & 0xFF) as usize;
        let nb1 = ((e1 >> 8) & 0xFF) as usize;
        let nb2 = ((e2 >> 8) & 0xFF) as usize;
        let nb3 = ((e3 >> 8) & 0xFF) as usize;

        *s0 = (e0 >> 16) as usize + ((w0 as usize) & ((1usize << nb0) - 1));
        *s1 = (e1 >> 16) as usize + ((w1 as usize) & ((1usize << nb1) - 1));
        *s2 = (e2 >> 16) as usize + ((w2 as usize) & ((1usize << nb2) - 1));
        *s3 = (e3 >> 16) as usize + ((w3 as usize) & ((1usize << nb3) - 1));

        *bp0 += nb0;
        *bp1 += nb1;
        *bp2 += nb2;
        *bp3 += nb3;

        let out4 = (e0 & 0xFF) | ((e1 & 0xFF) << 8) | ((e2 & 0xFF) << 16) | ((e3 & 0xFF) << 24);
        core::ptr::write_unaligned(dst.cast::<u32>(), out4.to_le());
    }
}

#[inline]
#[allow(clippy::similar_names)]
fn decode_payload_4way(body: &[u8], table: &TansTable, out: &mut [u8]) -> Result<()> {
    let n = out.len();
    if body.len() < 28 {
        return Err(Error::new("tans truncated 4-stream header"));
    }
    let mut s0 = usize::from(read_u16_le(body, 0)?);
    let mut s1 = usize::from(read_u16_le(body, 2)?);
    let mut s2 = usize::from(read_u16_le(body, 4)?);
    let mut s3 = usize::from(read_u16_le(body, 6)?);
    let mut bp0 = usize::from(body[8]);
    let mut bp1 = usize::from(body[9]);
    let mut bp2 = usize::from(body[10]);
    let mut bp3 = usize::from(body[11]);
    let l0 = read_u32_le(body, 12)? as usize;
    let l1 = read_u32_le(body, 16)? as usize;
    let l2 = read_u32_le(body, 20)? as usize;
    let l3 = read_u32_le(body, 24)? as usize;

    if s0 >= TABLE_SIZE
        || s1 >= TABLE_SIZE
        || s2 >= TABLE_SIZE
        || s3 >= TABLE_SIZE
        || bp0 >= 8
        || bp1 >= 8
        || bp2 >= 8
        || bp3 >= 8
    {
        return Err(Error::new("tans invalid initial state"));
    }

    let total_bits_bytes = l0
        .checked_add(l1)
        .and_then(|v| v.checked_add(l2))
        .and_then(|v| v.checked_add(l3))
        .ok_or_else(|| Error::new("tans lane length overflow"))?;
    let expected_len = 28usize
        .checked_add(total_bits_bytes)
        .and_then(|v| v.checked_add(8))
        .ok_or_else(|| Error::new("tans 4-stream length overflow"))?;
    if expected_len > body.len() {
        return Err(Error::new("tans 4-stream bits out of bounds"));
    }

    let lim0 = l0
        .checked_mul(8)
        .ok_or_else(|| Error::new("tans lane bit limit overflow"))?;
    let lim1 = l1
        .checked_mul(8)
        .ok_or_else(|| Error::new("tans lane bit limit overflow"))?;
    let lim2 = l2
        .checked_mul(8)
        .ok_or_else(|| Error::new("tans lane bit limit overflow"))?;
    let lim3 = l3
        .checked_mul(8)
        .ok_or_else(|| Error::new("tans lane bit limit overflow"))?;

    // SAFETY: `28 + l0 + l1 + l2 + l3 + 8 <= body.len()`, so all 4 lane pointers and any
    // `u64` read at `bp_k >> 3` with `bp_k <= lim_k` stay strictly within `body`.
    let p0 = unsafe { body.as_ptr().add(28) };
    let p1 = unsafe { p0.add(l0) };
    let p2 = unsafe { p1.add(l1) };
    let p3 = unsafe { p2.add(l2) };

    let tbl = table.dec.as_ptr();
    let dst = out.as_mut_ptr();
    let aligned = n & !3;
    let mut i = 0usize;

    while i < aligned {
        let min_rem = lim0
            .saturating_sub(bp0)
            .min(lim1.saturating_sub(bp1))
            .min(lim2.saturating_sub(bp2))
            .min(lim3.saturating_sub(bp3));
        let safe_steps = (min_rem / (TABLE_LOG as usize)).min((aligned - i) / 4);
        if safe_steps > 0 {
            let end_i = i + safe_steps * 4;
            while i < end_i {
                // SAFETY: `safe_steps` guarantees `bp_k <= lim_k` and `i + 4 <= aligned <= out.len()`.
                unsafe {
                    step_4way(
                        tbl,
                        p0,
                        p1,
                        p2,
                        p3,
                        &mut s0,
                        &mut s1,
                        &mut s2,
                        &mut s3,
                        &mut bp0,
                        &mut bp1,
                        &mut bp2,
                        &mut bp3,
                        dst.add(i),
                    );
                }
                i += 4;
            }
        } else {
            if bp0 > lim0 || bp1 > lim1 || bp2 > lim2 || bp3 > lim3 {
                return Err(Error::new("tans 4-stream bit offset out of bounds"));
            }
            // SAFETY: bounds checked immediately above and `i + 4 <= aligned <= out.len()`.
            unsafe {
                step_4way(
                    tbl,
                    p0,
                    p1,
                    p2,
                    p3,
                    &mut s0,
                    &mut s1,
                    &mut s2,
                    &mut s3,
                    &mut bp0,
                    &mut bp1,
                    &mut bp2,
                    &mut bp3,
                    dst.add(i),
                );
            }
            i += 4;
        }
    }

    let mut st = [s0, s1, s2, s3];
    let mut bp = [bp0, bp1, bp2, bp3];
    let ptrs = [p0, p1, p2, p3];
    let lims = [lim0, lim1, lim2, lim3];
    for j in aligned..n {
        let lane = j & 3;
        if bp[lane] > lims[lane] {
            return Err(Error::new("tans tail bit offset out of bounds"));
        }
        // SAFETY: `bp[lane] <= lims[lane]` checked above and `j < n == out.len()`.
        unsafe {
            let e = *tbl.add(st[lane]);
            let w = u64::from_le(core::ptr::read_unaligned(
                ptrs[lane].add(bp[lane] >> 3).cast::<u64>(),
            )) >> (bp[lane] & 7);
            let nb = ((e >> 8) & 0xFF) as usize;
            st[lane] = (e >> 16) as usize + ((w as usize) & ((1usize << nb) - 1));
            bp[lane] += nb;
            *dst.add(j) = e as u8;
        }
    }

    if bp[0] > lim0 || bp[1] > lim1 || bp[2] > lim2 || bp[3] > lim3 {
        return Err(Error::new("tans 4-stream final bit offset out of bounds"));
    }

    Ok(())
}
