// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Dual Plain / Gray-Tile RRR-15 bitmap codec with compressed class headers
//! (`AllZero`, `BitPack1..=4`, `Rice0..=2`), 4-way unrolled decoding, and fast
//! `O(tiles)` `bit` + `rank1` point queries.

use alloc::vec::Vec;

use crate::Result;
use crate::error::pivco_err;

use super::pack::{pack_classes_bp, unpack_classes_bp};

pub(crate) const MAX_RRR_BITS: usize = 8_192;
pub(crate) const MAX_RRR_TILES: usize = MAX_RRR_BITS.div_ceil(15) + 16; // 563

const OFFSET_MASK: [u64; 16] = [
    0,
    (1 << 1) - 1,
    (1 << 2) - 1,
    (1 << 3) - 1,
    (1 << 4) - 1,
    (1 << 5) - 1,
    (1 << 6) - 1,
    (1 << 7) - 1,
    (1 << 8) - 1,
    (1 << 9) - 1,
    (1 << 10) - 1,
    (1 << 11) - 1,
    (1 << 12) - 1,
    (1 << 13) - 1,
    (1 << 14) - 1,
    (1 << 15) - 1,
];

/// LSB-first 64-bit buffered bit writer.
pub(crate) struct BitWriter64<'a> {
    out: &'a mut Vec<u8>,
    buf: u64,
    bits: u32,
}

impl<'a> BitWriter64<'a> {
    #[inline]
    pub(crate) fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    pub(crate) fn write(&mut self, val: u64, nbits: u32) {
        debug_assert!(nbits <= 56);
        if nbits == 0 {
            return;
        }
        let cur_bits = self.bits;
        self.buf |= val << cur_bits;
        let next_bits = cur_bits + nbits;
        if next_bits >= 64 {
            self.out.extend_from_slice(&self.buf.to_le_bytes());
            self.buf = if cur_bits == 0 {
                0
            } else {
                val >> (64 - cur_bits)
            };
            self.bits = next_bits - 64;
        } else {
            self.bits = next_bits;
        }
    }

    #[inline]
    pub(crate) fn flush(&mut self) {
        if self.bits > 0 {
            let nbytes = (self.bits as usize).div_ceil(8);
            let bytes = self.buf.to_le_bytes();
            self.out.extend_from_slice(&bytes[..nbytes]);
            self.buf = 0;
            self.bits = 0;
        }
    }
}

#[inline]
pub(crate) const fn gray15(b: u16) -> u16 {
    (b ^ (b >> 1)) & 0x7FFF
}

#[inline]
pub(crate) const fn inv_gray15(mut g: u16) -> u16 {
    g ^= g >> 1;
    g ^= g >> 2;
    g ^= g >> 4;
    g ^= g >> 8;
    g & 0x7FFF
}

/// Decode-side RRR-15 tables (`<= 64 KiB` LUT: single `decode_plain` table).
///
/// Gray-coded tiles (`RrrGray`) decode through `decode_plain` followed by
/// [`inv_gray15`] (4 shifts + 4 XORs), avoiding a second 64 KiB decode table.
pub(crate) struct Rrr15DecodeTables {
    pub(crate) class_base: [u16; 17],
    pub(crate) class_count: [u16; 16],
    pub(crate) offset_bits: [u8; 16],
    pub(crate) decode_plain: [u16; 32_768],
}

#[allow(clippy::large_stack_arrays)]
const fn build_rrr15_decode_tables() -> Rrr15DecodeTables {
    let mut binom = [[0u32; 16]; 16];
    let mut n = 0usize;
    while n < 16 {
        binom[n][0] = 1;
        let mut k = 1usize;
        while k <= n {
            binom[n][k] = binom[n - 1][k - 1] + binom[n - 1][k];
            k += 1;
        }
        n += 1;
    }

    let mut class_base = [0u16; 17];
    let mut class_count = [0u16; 16];
    let mut offset_bits = [0u8; 16];
    let mut acc = 0u32;
    let mut c = 0usize;
    while c < 16 {
        class_base[c] = acc as u16;
        let cnt = binom[15][c];
        class_count[c] = cnt as u16;
        offset_bits[c] = if cnt <= 1 {
            0
        } else {
            ((cnt - 1).ilog2() + 1) as u8
        };
        acc += cnt;
        c += 1;
    }
    class_base[16] = acc as u16;

    let mut decode_plain = [0u16; 32_768];
    let mut cursor = [0u16; 16];

    let mut v = 0u32;
    while v < 32_768 {
        let cls = v.count_ones() as usize;
        let off = cursor[cls];
        cursor[cls] += 1;
        let idx = class_base[cls] as usize + off as usize;
        decode_plain[idx] = v as u16;
        v += 1;
    }

    Rrr15DecodeTables {
        class_base,
        class_count,
        offset_bits,
        decode_plain,
    }
}

/// Encoder-only lookup table mapping each 15-bit tile to its binomial offset.
/// Kept separate from [`RRR15_DECODE_TABLES`] so decode paths only touch the 64 KiB decode LUT.
#[allow(clippy::large_stack_arrays)]
const fn build_rrr15_encode_offset() -> [u16; 32_768] {
    let mut encode_offset = [0u16; 32_768];
    let mut cursor = [0u16; 16];
    let mut v = 0u32;
    while v < 32_768 {
        let cls = v.count_ones() as usize;
        encode_offset[v as usize] = cursor[cls];
        cursor[cls] += 1;
        v += 1;
    }
    encode_offset
}

static RRR15_DECODE_TABLES: Rrr15DecodeTables = build_rrr15_decode_tables();

/// Encoder-only binomial offset table (64 KiB); unused on decode paths.
static RRR15_ENCODE_OFFSET: [u16; 32_768] = build_rrr15_encode_offset();

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ClassHdrMode {
    AllZero = 0,
    BitPack1 = 1,
    BitPack2 = 2,
    BitPack3 = 3,
    BitPack4 = 4,
    Rice0 = 6,
    Rice1 = 7,
    Rice2 = 8,
}

impl ClassHdrMode {
    #[inline]
    pub(crate) fn from_u8_checked(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::AllZero),
            1 => Ok(Self::BitPack1),
            2 => Ok(Self::BitPack2),
            3 => Ok(Self::BitPack3),
            4 => Ok(Self::BitPack4),
            6 => Ok(Self::Rice0),
            7 => Ok(Self::Rice1),
            8 => Ok(Self::Rice2),
            _ => Err(pivco_err!("invalid RRR-15 ClassHdrMode: {v}")),
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum StreamTag {
    AllZero = 0,
    AllOne = 1,
    Raw = 2,
    RrrGray = 3,
    RrrPlain = 4,
}

#[inline]
fn eval_rrr15_cost_from_hist(
    hist: &[u16; 16],
    n_tiles: usize,
    ob_tab: &[u8; 16],
) -> (ClassHdrMode, usize) {
    let mut max_c = 0usize;
    let mut off_bits = 0usize;
    let mut rice0_bits = 0usize;
    let mut rice1_bits = 0usize;
    let mut rice2_bits = 0usize;
    for c in 0..16 {
        let cnt = usize::from(hist[c]);
        if cnt > 0 {
            max_c = c;
            off_bits += cnt * usize::from(ob_tab[c]);
            rice0_bits += cnt * (c + 1);
            rice1_bits += cnt * ((c >> 1) + 2);
            rice2_bits += cnt * ((c >> 2) + 3);
        }
    }
    if max_c == 0 {
        return (ClassHdrMode::AllZero, 1);
    }
    let bp_w = ((max_c as u8).ilog2() + 1) as usize;
    let mut best_mode = match bp_w {
        1 => ClassHdrMode::BitPack1,
        2 => ClassHdrMode::BitPack2,
        3 => ClassHdrMode::BitPack3,
        _ => ClassHdrMode::BitPack4,
    };
    let mut best_hdr_bits = n_tiles * bp_w;
    if rice0_bits < best_hdr_bits {
        best_hdr_bits = rice0_bits;
        best_mode = ClassHdrMode::Rice0;
    }
    if rice1_bits < best_hdr_bits {
        best_hdr_bits = rice1_bits;
        best_mode = ClassHdrMode::Rice1;
    }
    if rice2_bits < best_hdr_bits {
        best_hdr_bits = rice2_bits;
        best_mode = ClassHdrMode::Rice2;
    }
    let total_bytes = 1 + best_hdr_bits.div_ceil(8) + off_bits.div_ceil(8);
    (best_mode, total_bytes)
}

#[inline]
fn encode_rrr15_winner(
    tiles: &[u16],
    classes: &[u8],
    hdr_mode: ClassHdrMode,
    ob_tab: &[u8; 16],
    out: &mut Vec<u8>,
) {
    out.push(hdr_mode as u8);
    match hdr_mode {
        ClassHdrMode::AllZero => return,
        ClassHdrMode::BitPack1
        | ClassHdrMode::BitPack2
        | ClassHdrMode::BitPack3
        | ClassHdrMode::BitPack4 => {
            pack_classes_bp(u32::from(hdr_mode as u8), classes, out);
        }
        ClassHdrMode::Rice0 => {
            let mut bw = BitWriter64::new(out);
            for &c in classes {
                let q = u32::from(c);
                bw.write(1u64 << q, q + 1);
            }
            bw.flush();
        }
        ClassHdrMode::Rice1 => {
            let mut bw = BitWriter64::new(out);
            for &c in classes {
                let q = u32::from(c >> 1);
                let r = u64::from(c & 1);
                bw.write((1u64 << q) | (r << (q + 1)), q + 2);
            }
            bw.flush();
        }
        ClassHdrMode::Rice2 => {
            let mut bw = BitWriter64::new(out);
            for &c in classes {
                let q = u32::from(c >> 2);
                let r = u64::from(c & 3);
                bw.write((1u64 << q) | (r << (q + 1)), q + 3);
            }
            bw.flush();
        }
    }

    let enc_off = &RRR15_ENCODE_OFFSET;
    let n_tiles = tiles.len();
    let mut bw = BitWriter64::new(out);
    let mut t = 0usize;
    // SAFETY: `t + 4 <= n_tiles`, `classes[..]` values are in `0..=15`, and `tiles[..]` values
    // are 15-bit (`0..32_768`).
    unsafe {
        let tp = tiles.as_ptr();
        let cp = classes.as_ptr();
        while t + 4 <= n_tiles {
            let ob0 = u32::from(*ob_tab.get_unchecked(usize::from(*cp.add(t))));
            let ob1 = u32::from(*ob_tab.get_unchecked(usize::from(*cp.add(t + 1))));
            let ob2 = u32::from(*ob_tab.get_unchecked(usize::from(*cp.add(t + 2))));
            let ob3 = u32::from(*ob_tab.get_unchecked(usize::from(*cp.add(t + 3))));
            let o0 = u64::from(*enc_off.get_unchecked(usize::from(*tp.add(t))));
            let o1 = u64::from(*enc_off.get_unchecked(usize::from(*tp.add(t + 1))));
            let o2 = u64::from(*enc_off.get_unchecked(usize::from(*tp.add(t + 2))));
            let o3 = u64::from(*enc_off.get_unchecked(usize::from(*tp.add(t + 3))));
            let s1 = ob0;
            let s2 = s1 + ob1;
            let s3 = s2 + ob2;
            let packed = o0 | (o1 << s1) | (o2 << s2) | (o3 << s3);
            bw.write(packed, s3 + ob3);
            t += 4;
        }
        while t < n_tiles {
            let ob = u32::from(*ob_tab.get_unchecked(usize::from(*cp.add(t))));
            if ob > 0 {
                let off = u64::from(*enc_off.get_unchecked(usize::from(*tp.add(t))));
                bw.write(off, ob);
            }
            t += 1;
        }
    }
    bw.flush();
}

#[inline]
fn write_raw_words(words: &[u64], raw_bytes: usize, out: &mut Vec<u8>) {
    let full_words = raw_bytes >> 3;
    out.reserve(raw_bytes);
    for &word in words.iter().take(full_words) {
        out.extend_from_slice(&word.to_le_bytes());
    }
    let rem = raw_bytes & 7;
    if rem > 0 {
        let last = words[full_words].to_le_bytes();
        out.extend_from_slice(&last[..rem]);
    }
}

/// Encodes a bitmap of `n_bits` bits from `words` choosing the smallest of
/// `AllZero`, `AllOne`, `Raw`, `RrrGray`, and `RrrPlain`.
#[inline]
pub(crate) fn encode_stream_dual_v3(
    words: &[u64],
    n_bits: usize,
    known_ones: Option<usize>,
    use_hysteresis: bool,
    out: &mut Vec<u8>,
) -> StreamTag {
    if n_bits == 0 {
        out.push(StreamTag::AllZero as u8);
        return StreamTag::AllZero;
    }
    let n_words = n_bits.div_ceil(64);
    let ones = known_ones.unwrap_or_else(|| {
        words[..n_words]
            .iter()
            .map(|&w| w.count_ones() as usize)
            .sum()
    });
    if ones == 0 {
        out.push(StreamTag::AllZero as u8);
        return StreamTag::AllZero;
    }
    if ones == n_bits {
        out.push(StreamTag::AllOne as u8);
        return StreamTag::AllOne;
    }

    let raw_bytes = n_bits.div_ceil(8);
    let min_bits = if use_hysteresis { 48 } else { 16 };
    if n_bits < min_bits {
        out.push(StreamTag::Raw as u8);
        write_raw_words(words, raw_bytes, out);
        return StreamTag::Raw;
    }

    if n_bits >= 256 {
        let lo_o = (n_bits * 9) >> 5;
        let hi_o = n_bits - lo_o;
        if ones >= lo_o && ones <= hi_o {
            let mut trans = 0usize;
            let mut prev_msb = 0u64;
            for &w in &words[..n_words] {
                let g = w ^ (w << 1) ^ prev_msb;
                trans += g.count_ones() as usize;
                prev_msb = w >> 63;
            }
            let lo_t = (n_bits * 11) >> 5;
            let hi_t = n_bits - lo_t;
            if trans >= lo_t && trans <= hi_t {
                out.push(StreamTag::Raw as u8);
                write_raw_words(words, raw_bytes, out);
                return StreamTag::Raw;
            }
        }
    }

    let tbl = &RRR15_DECODE_TABLES;
    let n_tiles = n_bits.div_ceil(15);
    let mut plain_tiles = [0u16; MAX_RRR_TILES];
    let mut gray_tiles = [0u16; MAX_RRR_TILES];
    let mut plain_cls = [0u8; MAX_RRR_TILES];
    let mut gray_cls = [0u8; MAX_RRR_TILES];
    let mut plain_hist = [0u16; 16];
    let mut gray_hist = [0u16; 16];

    let mut t = 0usize;
    let mut bit_pos = 0usize;
    let full_tiles = n_bits / 15;
    let w_ptr = words.as_ptr();
    // SAFETY: `bit_pos + 60 <= n_bits <= words.len() * 64`, `t + 4 <= full_tiles <= MAX_RRR_TILES`,
    // and popcounts of 15-bit values are in `0..=15`.
    unsafe {
        while t + 4 <= full_tiles {
            let wi = bit_pos >> 6;
            let sh = bit_pos & 63;
            let chunk60 = if sh <= 4 {
                *w_ptr.add(wi) >> sh
            } else {
                (*w_ptr.add(wi) >> sh) | (*w_ptr.add(wi + 1) << (64 - sh))
            };
            let b0 = (chunk60 & 0x7FFF) as u16;
            let b1 = ((chunk60 >> 15) & 0x7FFF) as u16;
            let b2 = ((chunk60 >> 30) & 0x7FFF) as u16;
            let b3 = ((chunk60 >> 45) & 0x7FFF) as u16;

            let g0 = gray15(b0);
            let g1 = gray15(b1);
            let g2 = gray15(b2);
            let g3 = gray15(b3);

            let pc0 = b0.count_ones() as u8;
            let pc1 = b1.count_ones() as u8;
            let pc2 = b2.count_ones() as u8;
            let pc3 = b3.count_ones() as u8;

            let gc0 = g0.count_ones() as u8;
            let gc1 = g1.count_ones() as u8;
            let gc2 = g2.count_ones() as u8;
            let gc3 = g3.count_ones() as u8;

            *plain_tiles.get_unchecked_mut(t) = b0;
            *plain_tiles.get_unchecked_mut(t + 1) = b1;
            *plain_tiles.get_unchecked_mut(t + 2) = b2;
            *plain_tiles.get_unchecked_mut(t + 3) = b3;

            *gray_tiles.get_unchecked_mut(t) = g0;
            *gray_tiles.get_unchecked_mut(t + 1) = g1;
            *gray_tiles.get_unchecked_mut(t + 2) = g2;
            *gray_tiles.get_unchecked_mut(t + 3) = g3;

            *plain_cls.get_unchecked_mut(t) = pc0;
            *plain_cls.get_unchecked_mut(t + 1) = pc1;
            *plain_cls.get_unchecked_mut(t + 2) = pc2;
            *plain_cls.get_unchecked_mut(t + 3) = pc3;

            *gray_cls.get_unchecked_mut(t) = gc0;
            *gray_cls.get_unchecked_mut(t + 1) = gc1;
            *gray_cls.get_unchecked_mut(t + 2) = gc2;
            *gray_cls.get_unchecked_mut(t + 3) = gc3;

            *plain_hist.get_unchecked_mut(usize::from(pc0)) += 1;
            *plain_hist.get_unchecked_mut(usize::from(pc1)) += 1;
            *plain_hist.get_unchecked_mut(usize::from(pc2)) += 1;
            *plain_hist.get_unchecked_mut(usize::from(pc3)) += 1;

            *gray_hist.get_unchecked_mut(usize::from(gc0)) += 1;
            *gray_hist.get_unchecked_mut(usize::from(gc1)) += 1;
            *gray_hist.get_unchecked_mut(usize::from(gc2)) += 1;
            *gray_hist.get_unchecked_mut(usize::from(gc3)) += 1;

            t += 4;
            bit_pos += 60;
        }
    }
    while t < n_tiles {
        let rem = (n_bits - bit_pos).min(15);
        let wi = bit_pos >> 6;
        let sh = bit_pos & 63;
        let mut val = words[wi] >> sh;
        if sh + rem > 64 && wi + 1 < n_words {
            val |= words[wi + 1] << (64 - sh);
        }
        let plain = (val & ((1u64 << rem) - 1)) as u16;
        let gray = gray15(plain);
        let pc = plain.count_ones() as u8;
        let gc = gray.count_ones() as u8;
        plain_tiles[t] = plain;
        gray_tiles[t] = gray;
        plain_cls[t] = pc;
        gray_cls[t] = gc;
        plain_hist[usize::from(pc)] += 1;
        gray_hist[usize::from(gc)] += 1;
        t += 1;
        bit_pos += 15;
    }

    let (gray_mode, gray_bytes) = eval_rrr15_cost_from_hist(&gray_hist, n_tiles, &tbl.offset_bits);
    let (plain_mode, plain_bytes) =
        eval_rrr15_cost_from_hist(&plain_hist, n_tiles, &tbl.offset_bits);

    let raw_thresh = if use_hysteresis {
        raw_bytes.saturating_sub(raw_bytes >> 6)
    } else {
        raw_bytes
    };

    let mut best_tag = StreamTag::Raw;
    let mut best_len = raw_thresh;
    if gray_bytes + 2 < best_len {
        best_tag = StreamTag::RrrGray;
        best_len = gray_bytes + 2;
    }
    if plain_bytes + 2 < best_len {
        best_tag = StreamTag::RrrPlain;
    }

    match best_tag {
        StreamTag::RrrGray => {
            out.push(StreamTag::RrrGray as u8);
            let len_pos = out.len();
            out.extend_from_slice(&0u16.to_le_bytes());
            let start = out.len();
            encode_rrr15_winner(
                &gray_tiles[..n_tiles],
                &gray_cls[..n_tiles],
                gray_mode,
                &tbl.offset_bits,
                out,
            );
            let rrr_len = out.len() - start;
            debug_assert_eq!(rrr_len, gray_bytes);
            out[len_pos..len_pos + 2].copy_from_slice(&(rrr_len as u16).to_le_bytes());
        }
        StreamTag::RrrPlain => {
            out.push(StreamTag::RrrPlain as u8);
            let len_pos = out.len();
            out.extend_from_slice(&0u16.to_le_bytes());
            let start = out.len();
            encode_rrr15_winner(
                &plain_tiles[..n_tiles],
                &plain_cls[..n_tiles],
                plain_mode,
                &tbl.offset_bits,
                out,
            );
            let rrr_len = out.len() - start;
            debug_assert_eq!(rrr_len, plain_bytes);
            out[len_pos..len_pos + 2].copy_from_slice(&(rrr_len as u16).to_le_bytes());
        }
        StreamTag::Raw | StreamTag::AllZero | StreamTag::AllOne => {
            out.push(StreamTag::Raw as u8);
            write_raw_words(words, raw_bytes, out);
        }
    }
    best_tag
}

#[inline]
fn read_le_u64_at(data: &[u8], byte_pos: usize) -> u64 {
    u64::from_le_bytes([
        data[byte_pos],
        data[byte_pos + 1],
        data[byte_pos + 2],
        data[byte_pos + 3],
        data[byte_pos + 4],
        data[byte_pos + 5],
        data[byte_pos + 6],
        data[byte_pos + 7],
    ])
}

#[inline]
fn read_le_u64_clamped(data: &[u8], byte_pos: usize) -> u64 {
    let mut raw = [0u8; 8];
    let avail = data.len().saturating_sub(byte_pos).min(8);
    raw[..avail].copy_from_slice(&data[byte_pos..byte_pos + avail]);
    u64::from_le_bytes(raw)
}

fn decode_classes_checked(data: &[u8], n_classes: usize, out: &mut [u8]) -> Result<usize> {
    if data.is_empty() {
        return Err(pivco_err!("empty RRR class header"));
    }
    let mode = ClassHdrMode::from_u8_checked(data[0])?;
    if mode == ClassHdrMode::AllZero {
        out[..n_classes].fill(0);
        return Ok(1);
    }
    let body = &data[1..];
    match mode {
        ClassHdrMode::AllZero => Ok(1),
        ClassHdrMode::BitPack1
        | ClassHdrMode::BitPack2
        | ClassHdrMode::BitPack3
        | ClassHdrMode::BitPack4 => {
            let width = mode as usize;
            let need_bytes = (n_classes * width).div_ceil(8);
            if body.len() < need_bytes {
                return Err(pivco_err!("truncated RRR BitPack class header"));
            }
            unpack_classes_bp(u32::from(mode as u8), &body[..need_bytes], n_classes, out);
            Ok(1 + need_bytes)
        }
        ClassHdrMode::Rice0 | ClassHdrMode::Rice1 | ClassHdrMode::Rice2 => {
            let k = match mode {
                ClassHdrMode::Rice1 => 1usize,
                ClassHdrMode::Rice2 => 2usize,
                _ => 0usize,
            };
            let total_avail_bits = body.len() * 8;
            let mut bit_pos = 0usize;
            for dst in &mut out[..n_classes] {
                let mut q = 0usize;
                loop {
                    if bit_pos >= total_avail_bits {
                        return Err(pivco_err!("truncated RRR Rice class header"));
                    }
                    let bit = (body[bit_pos >> 3] >> (bit_pos & 7)) & 1;
                    bit_pos += 1;
                    if bit != 0 {
                        break;
                    }
                    q += 1;
                    if (q << k) > 15 {
                        return Err(pivco_err!("RRR Rice class value exceeds 15"));
                    }
                }
                let mut rem = 0usize;
                for j in 0..k {
                    if bit_pos >= total_avail_bits {
                        return Err(pivco_err!("truncated RRR Rice remainder"));
                    }
                    let bit = usize::from((body[bit_pos >> 3] >> (bit_pos & 7)) & 1);
                    rem |= bit << j;
                    bit_pos += 1;
                }
                let cls = (q << k) | rem;
                if cls > 15 {
                    return Err(pivco_err!("RRR Rice decoded class exceeds 15"));
                }
                *dst = cls as u8;
            }
            Ok(1 + bit_pos.div_ceil(8))
        }
    }
}

/// Validates an RRR-15 stream payload and returns the exact popcount of the decoded `n_bits`.
pub(crate) fn validate_rrr15_checked(src: &[u8], n_bits: usize, use_gray: bool) -> Result<usize> {
    if n_bits == 0 || n_bits > MAX_RRR_BITS {
        return Err(pivco_err!("invalid RRR n_bits: {n_bits}"));
    }
    if src.is_empty() {
        return Err(pivco_err!("empty RRR stream"));
    }
    let n_tiles = n_bits.div_ceil(15);
    let mut classes = [0u8; MAX_RRR_TILES];
    let hdr_len = decode_classes_checked(src, n_tiles, &mut classes)?;
    if src[0] == ClassHdrMode::AllZero as u8 {
        if src.len() != 1 {
            return Err(pivco_err!("trailing bytes in AllZero RRR stream"));
        }
        return Ok(0);
    }

    let tbl = &RRR15_DECODE_TABLES;
    let off_data = &src[hdr_len..];
    let avail_bits = off_data.len() * 8;
    let mut bit_pos = 0usize;
    let mut popcount = 0usize;
    let dec_lut = &tbl.decode_plain;

    for t in 0..n_tiles {
        let cu = usize::from(classes[t]);
        if cu > 15 {
            return Err(pivco_err!("RRR class exceeds 15"));
        }
        let ob = usize::from(tbl.offset_bits[cu]);
        let next_bit_pos = bit_pos
            .checked_add(ob)
            .ok_or_else(|| pivco_err!("RRR offset bit position overflow"))?;
        if next_bit_pos > avail_bits {
            return Err(pivco_err!("truncated RRR offset stream"));
        }
        let off = if ob == 0 {
            0usize
        } else {
            let byte_pos = bit_pos >> 3;
            let shift = bit_pos & 7;
            let raw = read_le_u64_clamped(off_data, byte_pos);
            bit_pos = next_bit_pos;
            ((raw >> shift) & OFFSET_MASK[ob]) as usize
        };
        if off >= usize::from(tbl.class_count[cu]) {
            return Err(pivco_err!("RRR offset out of binomial range"));
        }
        let idx = usize::from(tbl.class_base[cu]) + off;
        let raw_tile = dec_lut[idx];
        let mut tile = if use_gray {
            inv_gray15(raw_tile)
        } else {
            raw_tile
        };
        if t + 1 == n_tiles {
            let rem = n_bits % 15;
            if rem != 0 {
                tile &= (1u16 << rem) - 1;
            }
        }
        popcount += tile.count_ones() as usize;
    }

    let used_bytes = bit_pos.div_ceil(8);
    if used_bytes != off_data.len() {
        return Err(pivco_err!("RRR offset length mismatch"));
    }
    Ok(popcount)
}

#[inline]
fn decode_classes_rice_fast<const K: u32>(body: &[u8], n_classes: usize, out: &mut [u8]) -> usize {
    let mut byte_pos = 0usize;
    let mut buf = 0u64;
    let mut bits = 0u32;
    let mut total_bits = 0usize;
    let body_len = body.len();
    let rmask = (1u64 << K) - 1;

    macro_rules! refill {
        () => {
            if bits <= 32 {
                if byte_pos + 8 <= body_len {
                    let raw = read_le_u64_at(body, byte_pos);
                    let take = ((64 - bits) >> 3) as usize;
                    let mask = if take == 8 {
                        u64::MAX
                    } else {
                        (1u64 << (take * 8)) - 1
                    };
                    buf |= (raw & mask) << bits;
                    byte_pos += take;
                    bits += (take * 8) as u32;
                } else {
                    while bits <= 56 && byte_pos < body_len {
                        buf |= u64::from(body[byte_pos]) << bits;
                        byte_pos += 1;
                        bits += 8;
                    }
                }
            }
        };
    }

    refill!();
    for dst in &mut out[..n_classes] {
        if bits < 20 {
            refill!();
        }
        let q = buf.trailing_zeros();
        let shift = q + 1;
        let rem = if K > 0 { (buf >> shift) & rmask } else { 0 };
        let consume = shift + K;
        buf >>= consume;
        bits -= consume;
        *dst = ((q << K) | (rem as u32)) as u8;
        total_bits += consume as usize;
    }
    total_bits.div_ceil(8)
}

#[inline]
pub(crate) fn decode_classes_fast(data: &[u8], n_classes: usize, out: &mut [u8]) -> usize {
    debug_assert!(out.len() >= n_classes);
    let tag = data[0];
    if tag == ClassHdrMode::AllZero as u8 {
        out[..n_classes].fill(0);
        return 1;
    }
    let body = &data[1..];
    match tag {
        1..=4 => {
            let width = u32::from(tag);
            unpack_classes_bp(width, body, n_classes, out);
            1 + (n_classes * (width as usize)).div_ceil(8)
        }
        6 => 1 + decode_classes_rice_fast::<0>(body, n_classes, out),
        7 => 1 + decode_classes_rice_fast::<1>(body, n_classes, out),
        8 => 1 + decode_classes_rice_fast::<2>(body, n_classes, out),
        _ => {
            debug_assert!(false, "validated RRR class header tag");
            1
        }
    }
}

#[inline]
const fn decode_tile<const USE_GRAY: bool>(raw: u16) -> u16 {
    if USE_GRAY { inv_gray15(raw) } else { raw }
}

/// Decodes the first `limit_bits.min(n_bits)` bits of a validated RRR-15 stream into `out_words`.
#[inline]
pub(crate) fn decode_bitmap_rrr15_fast(
    src: &[u8],
    n_bits: usize,
    limit_bits: usize,
    use_gray: bool,
    out_words: &mut [u64],
    scratch_classes: &mut [u8],
) {
    if use_gray {
        decode_bitmap_rrr15_inner::<true>(src, n_bits, limit_bits, out_words, scratch_classes);
    } else {
        decode_bitmap_rrr15_inner::<false>(src, n_bits, limit_bits, out_words, scratch_classes);
    }
}

#[inline]
fn decode_bitmap_rrr15_inner<const USE_GRAY: bool>(
    src: &[u8],
    n_bits: usize,
    limit_bits: usize,
    out_words: &mut [u64],
    scratch_classes: &mut [u8],
) {
    let eff_bits = limit_bits.min(n_bits);
    if eff_bits == 0 {
        return;
    }
    let n_words = eff_bits.div_ceil(64);
    let n_tiles_total = n_bits.div_ceil(15);
    let n_tiles = eff_bits.div_ceil(15);

    if src[0] == ClassHdrMode::AllZero as u8 {
        out_words[..n_words].fill(0);
        return;
    }

    let tbl = &RRR15_DECODE_TABLES;
    let dec_lut = &tbl.decode_plain;
    let ob_tab = &tbl.offset_bits;
    let cb_tab = &tbl.class_base;

    let hdr_len = decode_classes_fast(src, n_tiles_total, scratch_classes);
    let off_data = &src[hdr_len..];
    let off_len = off_data.len();
    let out_ptr = out_words.as_mut_ptr();

    let mut bit_pos = 0usize;
    let mut acc = 0u64;
    let mut acc_bits = 0u32;
    let mut w_idx = 0usize;
    let mut t = 0usize;

    // SAFETY: `src` was validated by `validate_rrr15_checked`, so every class is `<= 15`,
    // every offset is within `class_count[c]`, `byte_pos + 8 <= off_len` is checked before
    // `read_le_u64_at`, and `w_idx < n_words <= out_words.len()`.
    unsafe {
        let cls_ptr = scratch_classes.as_ptr();
        while t + 4 <= n_tiles {
            let byte_pos = bit_pos >> 3;
            if byte_pos + 8 > off_len {
                break;
            }
            let c0 = usize::from(*cls_ptr.add(t));
            let c1 = usize::from(*cls_ptr.add(t + 1));
            let c2 = usize::from(*cls_ptr.add(t + 2));
            let c3 = usize::from(*cls_ptr.add(t + 3));

            let ob0 = usize::from(*ob_tab.get_unchecked(c0));
            let ob1 = usize::from(*ob_tab.get_unchecked(c1));
            let ob2 = usize::from(*ob_tab.get_unchecked(c2));
            let ob3 = usize::from(*ob_tab.get_unchecked(c3));

            let word = read_le_u64_at(off_data, byte_pos) >> (bit_pos & 7);
            let s1 = ob0;
            let s2 = s1 + ob1;
            let s3 = s2 + ob2;

            let off0 = (word & *OFFSET_MASK.get_unchecked(ob0)) as usize;
            let off1 = ((word >> s1) & *OFFSET_MASK.get_unchecked(ob1)) as usize;
            let off2 = ((word >> s2) & *OFFSET_MASK.get_unchecked(ob2)) as usize;
            let off3 = ((word >> s3) & *OFFSET_MASK.get_unchecked(ob3)) as usize;
            bit_pos += s3 + ob3;

            let t0 = u64::from(decode_tile::<USE_GRAY>(
                *dec_lut.get_unchecked(usize::from(*cb_tab.get_unchecked(c0)) + off0),
            ));
            let t1 = u64::from(decode_tile::<USE_GRAY>(
                *dec_lut.get_unchecked(usize::from(*cb_tab.get_unchecked(c1)) + off1),
            ));
            let t2 = u64::from(decode_tile::<USE_GRAY>(
                *dec_lut.get_unchecked(usize::from(*cb_tab.get_unchecked(c2)) + off2),
            ));
            let t3 = u64::from(decode_tile::<USE_GRAY>(
                *dec_lut.get_unchecked(usize::from(*cb_tab.get_unchecked(c3)) + off3),
            ));

            let chunk60 = t0 | (t1 << 15) | (t2 << 30) | (t3 << 45);
            acc |= chunk60 << acc_bits;
            acc_bits += 60;
            if acc_bits >= 64 {
                *out_ptr.add(w_idx) = acc;
                w_idx += 1;
                acc_bits -= 64;
                acc = if acc_bits == 0 {
                    0
                } else {
                    chunk60 >> (60 - acc_bits)
                };
            }
            t += 4;
        }
    }

    while t < n_tiles {
        let cu = usize::from(scratch_classes[t]);
        let ob = usize::from(ob_tab[cu]);
        let off = if ob == 0 {
            0usize
        } else {
            let byte_pos = bit_pos >> 3;
            let shift = bit_pos & 7;
            let raw = read_le_u64_clamped(off_data, byte_pos);
            bit_pos += ob;
            ((raw >> shift) & OFFSET_MASK[ob]) as usize
        };
        let tile = u64::from(decode_tile::<USE_GRAY>(
            dec_lut[usize::from(cb_tab[cu]) + off],
        ));
        acc |= tile << acc_bits;
        acc_bits += 15;
        if acc_bits >= 64 {
            if w_idx < n_words {
                out_words[w_idx] = acc;
            }
            w_idx += 1;
            acc_bits -= 64;
            acc = if acc_bits == 0 {
                0
            } else {
                tile >> (15 - acc_bits)
            };
        }
        t += 1;
    }

    if acc_bits > 0 && w_idx < n_words {
        out_words[w_idx] = acc;
        w_idx += 1;
    }
    while w_idx < n_words {
        out_words[w_idx] = 0;
        w_idx += 1;
    }

    let rem = eff_bits & 63;
    if rem != 0 {
        out_words[n_words - 1] &= (1u64 << rem) - 1;
    }
}

/// Computes `(bit(pos), rank1(pos))` on a validated RRR-15 stream.
#[inline]
#[must_use]
pub(crate) fn rrr15_bit_and_rank1_fast(
    src: &[u8],
    n_bits: usize,
    pos: usize,
    use_gray: bool,
) -> (bool, usize) {
    if src[0] == ClassHdrMode::AllZero as u8 {
        return (false, 0);
    }
    let tbl = &RRR15_DECODE_TABLES;
    let ob_tab = &tbl.offset_bits;
    let cb_tab = &tbl.class_base;
    let n_tiles = n_bits.div_ceil(15);
    let target_tile = pos / 15;
    let in_tile = pos % 15;

    let mut classes = [0u8; MAX_RRR_TILES];
    let hdr_len = decode_classes_fast(src, n_tiles, &mut classes);
    let off_data = &src[hdr_len..];
    let off_len = off_data.len();

    if !use_gray {
        let mut rank1 = 0usize;
        let mut bit_pos = 0usize;
        for &c in &classes[..target_tile] {
            let cu = usize::from(c);
            rank1 += cu;
            bit_pos += usize::from(ob_tab[cu]);
        }
        let cu = usize::from(classes[target_tile]);
        let ob = usize::from(ob_tab[cu]);
        let off = if ob == 0 {
            0usize
        } else {
            let byte_pos = bit_pos >> 3;
            let shift = bit_pos & 7;
            let raw = read_le_u64_clamped(off_data, byte_pos);
            ((raw >> shift) & OFFSET_MASK[ob]) as usize
        };
        let tile = tbl.decode_plain[usize::from(cb_tab[cu]) + off];
        let mask_before = (1u16 << in_tile) - 1;
        rank1 += (tile & mask_before).count_ones() as usize;
        let bit = ((tile >> in_tile) & 1) != 0;
        return (bit, rank1);
    }

    let dec_lut = &tbl.decode_plain;
    let mut bit_pos = 0usize;
    let mut rank1 = 0usize;
    let mut t = 0usize;
    // SAFETY: `src` was validated by `validate_rrr15_checked`; `byte_pos + 8 <= off_len` is
    // checked before each `read_le_u64_at`.
    unsafe {
        while t + 4 <= target_tile {
            let byte_pos = bit_pos >> 3;
            if byte_pos + 8 > off_len {
                break;
            }
            let c0 = usize::from(classes[t]);
            let c1 = usize::from(classes[t + 1]);
            let c2 = usize::from(classes[t + 2]);
            let c3 = usize::from(classes[t + 3]);
            let ob0 = usize::from(*ob_tab.get_unchecked(c0));
            let ob1 = usize::from(*ob_tab.get_unchecked(c1));
            let ob2 = usize::from(*ob_tab.get_unchecked(c2));
            let ob3 = usize::from(*ob_tab.get_unchecked(c3));
            let word = read_le_u64_at(off_data, byte_pos) >> (bit_pos & 7);
            let s1 = ob0;
            let s2 = s1 + ob1;
            let s3 = s2 + ob2;
            let off0 = (word & *OFFSET_MASK.get_unchecked(ob0)) as usize;
            let off1 = ((word >> s1) & *OFFSET_MASK.get_unchecked(ob1)) as usize;
            let off2 = ((word >> s2) & *OFFSET_MASK.get_unchecked(ob2)) as usize;
            let off3 = ((word >> s3) & *OFFSET_MASK.get_unchecked(ob3)) as usize;
            bit_pos += s3 + ob3;
            let t0 =
                inv_gray15(*dec_lut.get_unchecked(usize::from(*cb_tab.get_unchecked(c0)) + off0));
            let t1 =
                inv_gray15(*dec_lut.get_unchecked(usize::from(*cb_tab.get_unchecked(c1)) + off1));
            let t2 =
                inv_gray15(*dec_lut.get_unchecked(usize::from(*cb_tab.get_unchecked(c2)) + off2));
            let t3 =
                inv_gray15(*dec_lut.get_unchecked(usize::from(*cb_tab.get_unchecked(c3)) + off3));
            rank1 +=
                (t0.count_ones() + t1.count_ones() + t2.count_ones() + t3.count_ones()) as usize;
            t += 4;
        }
    }
    while t < target_tile {
        let cu = usize::from(classes[t]);
        let ob = usize::from(ob_tab[cu]);
        let off = if ob == 0 {
            0usize
        } else {
            let byte_pos = bit_pos >> 3;
            let shift = bit_pos & 7;
            let raw = read_le_u64_clamped(off_data, byte_pos);
            bit_pos += ob;
            ((raw >> shift) & OFFSET_MASK[ob]) as usize
        };
        let tile = inv_gray15(dec_lut[usize::from(cb_tab[cu]) + off]);
        rank1 += tile.count_ones() as usize;
        t += 1;
    }

    let cu = usize::from(classes[target_tile]);
    let ob = usize::from(ob_tab[cu]);
    let off = if ob == 0 {
        0usize
    } else {
        let byte_pos = bit_pos >> 3;
        let shift = bit_pos & 7;
        let raw = read_le_u64_clamped(off_data, byte_pos);
        ((raw >> shift) & OFFSET_MASK[ob]) as usize
    };
    let tile = inv_gray15(dec_lut[usize::from(cb_tab[cu]) + off]);
    let mask_before = (1u16 << in_tile) - 1;
    rank1 += (tile & mask_before).count_ones() as usize;
    let bit = ((tile >> in_tile) & 1) != 0;
    (bit, rank1)
}

/// Computes `rank1(prefix_len)` on a validated RRR-15 stream.
#[inline]
#[must_use]
pub(crate) fn rrr15_rank1_fast(
    src: &[u8],
    n_bits: usize,
    prefix_len: usize,
    use_gray: bool,
) -> usize {
    if prefix_len == 0 || src[0] == ClassHdrMode::AllZero as u8 {
        return 0;
    }
    if prefix_len < n_bits {
        return rrr15_bit_and_rank1_fast(src, n_bits, prefix_len, use_gray).1;
    }
    let (last_bit, rank) = rrr15_bit_and_rank1_fast(src, n_bits, n_bits - 1, use_gray);
    rank + usize::from(last_bit)
}
