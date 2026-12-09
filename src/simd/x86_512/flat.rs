// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! AVX-512 flat-subtree unpack and pack kernels (`VPMULTISHIFTQB` and `VPERMB`).

use core::arch::x86_64::_mm256_loadu_si256;
use core::arch::x86_64::_mm256_maskz_loadu_epi8;
use core::arch::x86_64::_mm512_and_si512;
use core::arch::x86_64::_mm512_loadu_si512;
use core::arch::x86_64::_mm512_madd_epi16;
use core::arch::x86_64::_mm512_maddubs_epi16;
use core::arch::x86_64::_mm512_mask_storeu_epi8;
use core::arch::x86_64::_mm512_maskz_loadu_epi8;
use core::arch::x86_64::_mm512_multishift_epi64_epi8;
use core::arch::x86_64::_mm512_or_si512;
use core::arch::x86_64::_mm512_permutex2var_epi8;
use core::arch::x86_64::_mm512_permutexvar_epi8;
use core::arch::x86_64::_mm512_set1_epi8;
use core::arch::x86_64::_mm512_set1_epi16;
use core::arch::x86_64::_mm512_set1_epi32;
use core::arch::x86_64::_mm512_set1_epi64;
use core::arch::x86_64::_mm512_slli_epi16;
use core::arch::x86_64::_mm512_slli_epi32;
use core::arch::x86_64::_mm512_srli_epi64;
use core::arch::x86_64::_mm512_storeu_si512;
use core::arch::x86_64::_mm512_sub_epi8;
use core::arch::x86_64::_mm512_ternarylogic_epi64;

use super::{low_mask, raw_window};

// Replicate a narrow code alphabet across the 64-byte lookup table. VPERMB
// then discards the unwanted high bits as part of its native index wrapping.
const fn flat_lookup_indices() -> [[u8; 64]; 7] {
    let mut tables = [[0u8; 64]; 7];
    let mut d = 2;
    while d <= 6 {
        let mut j = 0;
        while j < 64 {
            tables[d][j] = (j & ((1 << d) - 1)) as u8;
            j += 1;
        }
        d += 1;
    }
    tables
}

static FLAT_LOOKUP_INDICES: [[u8; 64]; 7] = flat_lookup_indices();

/// Per code width `d`: the `VPERMB` index that gives qword `q` bytes `d * q..d * q + 8` of a
/// 64-code chunk, and the `VPMULTISHIFTQB` bit offset `d * (j % 8)` of code `j` in its qword.
const fn flat_tables() -> [([u8; 64], [u8; 64]); 8] {
    let mut tables = [([0u8; 64], [0u8; 64]); 8];
    let mut d = 2;
    while d <= 7 {
        let mut j = 0;
        while j < 64 {
            let src = d * (j / 8) + j % 8;
            tables[d].0[j] = if src < 63 { src as u8 } else { 63 };
            tables[d].1[j] = (d * (j % 8)) as u8;
            j += 1;
        }
        d += 1;
    }
    tables
}

static FLAT_TABLES: [([u8; 64], [u8; 64]); 8] = flat_tables();

/// Unpacks two nibbles per source byte with one widening load per 64 symbols.
///
/// # Safety
/// CPU supports the declared features, `packed` covers `ceil(n/2)` bytes and
/// `out` covers `n` writable bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")]
pub(in crate::simd) unsafe fn unpack_flat_d4_avx512(
    n: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: *mut u8,
) {
    use core::arch::x86_64::{_mm_loadu_si128, _mm512_broadcast_i32x4, _mm512_cvtepu8_epi16};
    // SAFETY: The lookup has 16 initialized symbols. Prefix and bulk loads need
    // exactly 32 packed bytes; tail loads/stores mask out every remaining lane.
    unsafe {
        let lut = _mm512_broadcast_i32x4(_mm_loadu_si128(c2s.as_ptr().cast()));
        macro_rules! decode {
            ($raw:expr) => {{
                let words = _mm512_cvtepu8_epi16($raw);
                // The low nibble remains in each low byte; shifting puts the
                // high nibble in the high byte. The repeated LUT ignores the
                // other bits via VPERMB's six-bit index wrapping.
                let codes = _mm512_or_si512(words, _mm512_slli_epi16::<4>(words));
                _mm512_permutexvar_epi8(codes, lut)
            }};
        }
        let p = packed.as_ptr();
        let mut i = 0;
        let mut byte = 0;
        let lead = out.align_offset(64);
        if n >= 1024 && lead != 0 && lead.is_multiple_of(2) {
            let syms = decode!(_mm256_loadu_si256(p.cast()));
            _mm512_mask_storeu_epi8(out.cast(), low_mask(lead), syms);
            i = lead;
            byte = lead / 2;
        }
        // Four independent groups amortize cursor/loop instructions and keep
        // the widening and lookup pipelines occupied without extra input reads.
        while i + 256 <= n {
            let syms0 = decode!(_mm256_loadu_si256(p.add(byte).cast()));
            let syms1 = decode!(_mm256_loadu_si256(p.add(byte + 32).cast()));
            let syms2 = decode!(_mm256_loadu_si256(p.add(byte + 64).cast()));
            let syms3 = decode!(_mm256_loadu_si256(p.add(byte + 96).cast()));
            _mm512_storeu_si512(out.add(i).cast(), syms0);
            _mm512_storeu_si512(out.add(i + 64).cast(), syms1);
            _mm512_storeu_si512(out.add(i + 128).cast(), syms2);
            _mm512_storeu_si512(out.add(i + 192).cast(), syms3);
            i += 256;
            byte += 128;
        }
        while i + 64 <= n {
            let syms = decode!(_mm256_loadu_si256(p.add(byte).cast()));
            _mm512_storeu_si512(out.add(i).cast(), syms);
            i += 64;
            byte += 32;
        }
        if i < n {
            let raw =
                _mm256_maskz_loadu_epi8(low_mask((n - i).div_ceil(2)) as u32, p.add(byte).cast());
            _mm512_mask_storeu_epi8(out.add(i).cast(), low_mask(n - i), decode!(raw));
        }
    }
}

/// Unpacks six-bit codes using a fixed 48-byte input window per 64 symbols.
///
/// # Safety
/// CPU supports the declared features, `packed` covers `ceil(6*n/8)` bytes and
/// `out` covers `n` writable bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")]
pub(in crate::simd) unsafe fn unpack_flat_d6_avx512(
    n: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: *mut u8,
) {
    use core::arch::x86_64::_mm512_maskz_loadu_epi64;
    let (spread, shifts) = &FLAT_TABLES[6];
    // SAFETY: Lookup vectors contain 64 bytes. Full groups read exactly six
    // qwords, so no loop-time physical-window check or input overread is needed.
    // Partial groups mask every input byte and output byte to its logical bound.
    unsafe {
        let spread = _mm512_loadu_si512(spread.as_ptr().cast());
        let shifts = _mm512_loadu_si512(shifts.as_ptr().cast());
        let lut = _mm512_loadu_si512(c2s.as_ptr().cast());
        macro_rules! decode {
            ($raw:expr) => {{
                let codes =
                    _mm512_multishift_epi64_epi8(shifts, _mm512_permutexvar_epi8(spread, $raw));
                // VPERMB uses exactly the low six bits of each code.
                _mm512_permutexvar_epi8(codes, lut)
            }};
        }
        let p = packed.as_ptr();
        let mut i = 0;
        let mut byte = 0;
        let lead = out.align_offset(64);
        if n >= 1024 && lead != 0 && lead.is_multiple_of(4) {
            let syms = decode!(_mm512_maskz_loadu_epi64(0x3F, p.cast()));
            _mm512_mask_storeu_epi8(out.cast(), low_mask(lead), syms);
            i = lead;
            byte = lead * 6 / 8;
        }
        while i + 64 <= n {
            let syms = decode!(_mm512_maskz_loadu_epi64(0x3F, p.add(byte).cast()));
            _mm512_storeu_si512(out.add(i).cast(), syms);
            i += 64;
            byte += 48;
        }
        if i < n {
            let raw =
                _mm512_maskz_loadu_epi8(low_mask(((n - i) * 6).div_ceil(8)), p.add(byte).cast());
            _mm512_mask_storeu_epi8(out.add(i).cast(), low_mask(n - i), decode!(raw));
        }
    }
}

/// Unpacks `n` `d`-bit codes (`2 <= d <= 6`, packed LSB first) through `c2s` into `out`, 64 codes
/// per step: `VPERMB` gives each 8-code qword the `d` bytes that hold its codes,
/// `VPMULTISHIFTQB` moves each code to its own byte, and a second `VPERMB` maps codes to symbols.
///
/// # Safety
///
/// `packed` holds at least `(n * d).div_ceil(8)` bytes and `out` is valid for `n` writes. Loads
/// are masked to `packed`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")]
pub(in crate::simd) unsafe fn unpack_flat_avx512(
    d: u8,
    n: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: *mut u8,
) {
    let du = usize::from(d);
    let (spread, shifts) = &FLAT_TABLES[du];
    // SAFETY: the tables hold 64 bytes each.
    let (spread, shifts, lut) = unsafe {
        (
            _mm512_loadu_si512(spread.as_ptr().cast()),
            _mm512_loadu_si512(shifts.as_ptr().cast()),
            _mm512_loadu_si512(c2s.as_ptr().cast()),
        )
    };
    // SAFETY: Each row has 64 initialized indices in the alphabet's range.
    let lookup_indices = unsafe { _mm512_loadu_si512(FLAT_LOOKUP_INDICES[du].as_ptr().cast()) };
    let lut = _mm512_permutexvar_epi8(lookup_indices, lut);
    let step = 8 * du;
    let mut i = 0usize;
    let mut byte = 0usize;
    let lead = out.align_offset(64);
    if n >= 1024 && lead != 0 && lead.is_multiple_of(8) {
        // SAFETY: n >= 1024 covers the first 64 codes; the masked store writes
        // only the prefix. Whole groups of eight codes end on a packed-byte boundary.
        unsafe {
            let src = raw_window(packed, 0);
            let codes = _mm512_multishift_epi64_epi8(shifts, _mm512_permutexvar_epi8(spread, src));
            let syms = _mm512_permutexvar_epi8(codes, lut);
            _mm512_mask_storeu_epi8(out.cast(), low_mask(lead), syms);
        }
        i = lead;
        byte = lead * du / 8;
    }
    while i < n {
        // SAFETY: AVX-512 is enabled here; the load is masked to `packed`.
        let src = unsafe { raw_window(packed, byte) };
        let codes = _mm512_multishift_epi64_epi8(shifts, _mm512_permutexvar_epi8(spread, src));
        let syms = _mm512_permutexvar_epi8(codes, lut);
        if i + 64 <= n {
            // SAFETY: `i + 64 <= n`.
            unsafe { _mm512_storeu_si512(out.add(i).cast(), syms) };
        } else {
            // SAFETY: the masked store writes `out[i..n]`.
            unsafe { _mm512_mask_storeu_epi8(out.add(i).cast(), low_mask(n - i), syms) };
        }
        i += 64;
        byte += step;
    }
}

/// Unpacks `n` 7-bit codes through the 128-entry `c2s` into `out`, 64 codes per step, as
/// [`unpack_flat_avx512`] does but looking codes up with a two-table `VPERMI2B`.
///
/// # Safety
///
/// `packed` holds at least `(n * 7).div_ceil(8)` bytes and `out` is valid for `n` writes. Loads
/// are masked to `packed`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")]
pub(in crate::simd) unsafe fn unpack_flat_d7_avx512(
    n: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    out: *mut u8,
) {
    let (spread, shifts) = &FLAT_TABLES[7];
    // SAFETY: the tables hold 64 bytes each and `c2s` 256.
    let (spread, shifts, lut_lo, lut_hi) = unsafe {
        (
            _mm512_loadu_si512(spread.as_ptr().cast()),
            _mm512_loadu_si512(shifts.as_ptr().cast()),
            _mm512_loadu_si512(c2s.as_ptr().cast()),
            _mm512_loadu_si512(c2s.as_ptr().add(64).cast()),
        )
    };
    // VPERMI2B already wraps indices to seven bits over the two source tables.
    let mut i = 0usize;
    let mut byte = 0usize;
    let lead = out.align_offset(64);
    if n >= 1024 && lead != 0 && lead.is_multiple_of(8) {
        // SAFETY: The first 64 codes exist and the masked prefix store is bounded.
        unsafe {
            let src = raw_window(packed, 0);
            let codes = _mm512_multishift_epi64_epi8(shifts, _mm512_permutexvar_epi8(spread, src));
            let syms = _mm512_permutex2var_epi8(lut_lo, codes, lut_hi);
            _mm512_mask_storeu_epi8(out.cast(), low_mask(lead), syms);
        }
        i = lead;
        byte = lead * 7 / 8;
    }
    while i < n {
        // SAFETY: AVX-512 is enabled here; the load is masked to `packed`.
        let src = unsafe { raw_window(packed, byte) };
        let codes = _mm512_multishift_epi64_epi8(shifts, _mm512_permutexvar_epi8(spread, src));
        let syms = _mm512_permutex2var_epi8(lut_lo, codes, lut_hi);
        if i + 64 <= n {
            // SAFETY: `i + 64 <= n`.
            unsafe { _mm512_storeu_si512(out.add(i).cast(), syms) };
        } else {
            // SAFETY: the masked store writes `out[i..n]`.
            unsafe { _mm512_mask_storeu_epi8(out.add(i).cast(), low_mask(n - i), syms) };
        }
        i += 64;
        byte += 56;
    }
}

/// Packs 7-bit codes (`ranks[i] - base_rank`) 64 at a time into 56 bytes: shifts merge byte
/// pairs into 14-bit, then 28-bit, then 56-bit fields, and `VPERMB` drops each qword's top byte.
/// Returns how many codes it packed, a multiple of 64.
/// Packs 64 `D`-bit flat-subtree codes `(ranks[i] - base_rank)` per AVX-512 step into `out_ptr`
/// for any `d` in `2..=8`, returning the number of codes packed (a multiple of 64).
///
/// # Safety
///
/// The CPU must support `AVX512F+BW+VL+VBMI+VBMI2`, and `out_ptr` must hold at least
/// `(ranks.len() * usize::from(d)).div_ceil(8)` bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2")]
pub(in crate::simd) unsafe fn pack_flat_codes_avx512(
    d: u8,
    ranks: &[u8],
    base_rank: u8,
    out_ptr: *mut u8,
) -> usize {
    match d {
        // SAFETY: `d` selects the matching bit-width kernel; `out_ptr` holds `ceil(len * d / 8)`.
        2 => unsafe { pack_flat_d2_avx512(ranks, base_rank, out_ptr) },
        3 => unsafe { pack_flat_d3_avx512(ranks, base_rank, out_ptr) },
        4 => unsafe { pack_flat_d4_avx512(ranks, base_rank, out_ptr) },
        5 => unsafe { pack_flat_ryg_avx512::<5, 12>(ranks, base_rank, &PACK5_GATHER, out_ptr) },
        6 => unsafe { pack_flat_ryg_avx512::<6, 8>(ranks, base_rank, &PACK6_GATHER, out_ptr) },
        7 => unsafe { pack_flat_ryg_avx512::<7, 4>(ranks, base_rank, &PACK7_GATHER, out_ptr) },
        8 => unsafe { pack_flat_d8_avx512(ranks, base_rank, out_ptr) },
        _ => 0,
    }
}

/// D=2: 4x `VPERMB` gather at stride 4 + shift + OR (64 codes -> 16 bytes per iter).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
unsafe fn pack_flat_d2_avx512(ranks: &[u8], base_rank: u8, out_ptr: *mut u8) -> usize {
    const fn d2_shuf(offset: u8) -> [u8; 64] {
        let mut t = [0u8; 64];
        let mut j = 0;
        while j < 16 {
            t[j] = (j as u8) * 4 + offset;
            j += 1;
        }
        t
    }
    static SHUF0: [u8; 64] = d2_shuf(0);
    static SHUF1: [u8; 64] = d2_shuf(1);
    static SHUF2: [u8; 64] = d2_shuf(2);
    static SHUF3: [u8; 64] = d2_shuf(3);

    let base = _mm512_set1_epi8(base_rank as i8);
    let mask2 = _mm512_set1_epi8(0x03);
    // SAFETY: each static table is 64 bytes.
    let (s0, s1, s2, s3) = unsafe {
        (
            _mm512_loadu_si512(SHUF0.as_ptr().cast()),
            _mm512_loadu_si512(SHUF1.as_ptr().cast()),
            _mm512_loadu_si512(SHUF2.as_ptr().cast()),
            _mm512_loadu_si512(SHUF3.as_ptr().cast()),
        )
    };
    let mut i = 0usize;
    while i + 64 <= ranks.len() {
        // SAFETY: `i + 64 <= ranks.len()`; 16 output bytes lie within `(ranks.len() * 2).div_ceil(8)`.
        unsafe {
            let cb = _mm512_and_si512(
                _mm512_sub_epi8(_mm512_loadu_si512(ranks.as_ptr().add(i).cast()), base),
                mask2,
            );
            let g0 = _mm512_permutexvar_epi8(s0, cb);
            let g1 = _mm512_permutexvar_epi8(s1, cb);
            let g2 = _mm512_permutexvar_epi8(s2, cb);
            let g3 = _mm512_permutexvar_epi8(s3, cb);
            let packed = _mm512_or_si512(
                _mm512_or_si512(g0, _mm512_slli_epi32::<2>(g1)),
                _mm512_or_si512(_mm512_slli_epi32::<4>(g2), _mm512_slli_epi32::<6>(g3)),
            );
            _mm512_mask_storeu_epi8(out_ptr.add(i >> 2).cast(), 0xFFFF, packed);
        }
        i += 64;
    }
    i
}

/// D=3: 4-group `VPMULTISHIFTQB` + `VPERMB` compact (64 codes -> 24 bytes per iter,
/// `avx512_pack.h:129-158`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
unsafe fn pack_flat_d3_avx512(ranks: &[u8], base_rank: u8, out_ptr: *mut u8) -> usize {
    let base = _mm512_set1_epi8(base_rank as i8);
    let ma = _mm512_set1_epi64(0x0000_0007_0000_0007_u64 as i64);
    let mb = _mm512_set1_epi64(0x0000_0700_0000_0700_u64 as i64);
    let mc = _mm512_set1_epi64(0x0007_0000_0007_0000_u64 as i64);
    let md = _mm512_set1_epi64(0x0700_0000_0700_0000_u64 as i64);
    let ca = _mm512_set1_epi64(0x0000_0000_0008_1C00_u64 as i64);
    let cb_ctrl = _mm512_set1_epi64(0x0000_0000_0029_2105_u64 as i64);
    let cc = _mm512_set1_epi64(0x0000_0000_002E_120A_u64 as i64);
    let cd = _mm512_set1_epi64(0x0000_0000_0033_1700_u64 as i64);
    // SAFETY: `PACK3_GATHER` is 64 bytes.
    let gather = unsafe { _mm512_loadu_si512(PACK3_GATHER.as_ptr().cast()) };
    let mut i = 0usize;
    while i + 64 <= ranks.len() {
        // SAFETY: `i + 64 <= ranks.len()`; 24 output bytes lie within `(ranks.len() * 3).div_ceil(8)`.
        unsafe {
            let cb = _mm512_sub_epi8(_mm512_loadu_si512(ranks.as_ptr().add(i).cast()), base);
            let g0 = _mm512_multishift_epi64_epi8(ca, _mm512_and_si512(cb, ma));
            let g1 = _mm512_multishift_epi64_epi8(cb_ctrl, _mm512_and_si512(cb, mb));
            let g2 = _mm512_multishift_epi64_epi8(cc, _mm512_and_si512(cb, mc));
            let g3 = _mm512_multishift_epi64_epi8(cd, _mm512_and_si512(cb, md));
            let packed = _mm512_or_si512(_mm512_or_si512(g0, g1), _mm512_or_si512(g2, g3));
            let compact = _mm512_permutexvar_epi8(gather, packed);
            _mm512_mask_storeu_epi8(out_ptr.add((i * 3) >> 3).cast(), 0x00FF_FFFF, compact);
        }
        i += 64;
    }
    i
}

/// D=4: 2x `VPERMB` gather at stride 2 + shift + OR (64 codes -> 32 bytes per iter).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
unsafe fn pack_flat_d4_avx512(ranks: &[u8], base_rank: u8, out_ptr: *mut u8) -> usize {
    const fn d4_shuf(offset: u8) -> [u8; 64] {
        let mut t = [0u8; 64];
        let mut j = 0;
        while j < 32 {
            t[j] = (j as u8) * 2 + offset;
            j += 1;
        }
        t
    }
    static SHUF0: [u8; 64] = d4_shuf(0);
    static SHUF1: [u8; 64] = d4_shuf(1);

    let base = _mm512_set1_epi8(base_rank as i8);
    let mask4 = _mm512_set1_epi8(0x0F);
    // SAFETY: each static table is 64 bytes.
    let (s0, s1) = unsafe {
        (
            _mm512_loadu_si512(SHUF0.as_ptr().cast()),
            _mm512_loadu_si512(SHUF1.as_ptr().cast()),
        )
    };
    let mut i = 0usize;
    while i + 64 <= ranks.len() {
        // SAFETY: `i + 64 <= ranks.len()`; 32 output bytes lie within `(ranks.len() * 4).div_ceil(8)`.
        unsafe {
            let cb = _mm512_and_si512(
                _mm512_sub_epi8(_mm512_loadu_si512(ranks.as_ptr().add(i).cast()), base),
                mask4,
            );
            let g0 = _mm512_permutexvar_epi8(s0, cb);
            let g1 = _mm512_permutexvar_epi8(s1, cb);
            let packed = _mm512_or_si512(g0, _mm512_slli_epi32::<4>(g1));
            _mm512_mask_storeu_epi8(out_ptr.add(i >> 1).cast(), 0xFFFF_FFFF, packed);
        }
        i += 64;
    }
    i
}

/// D=5/6/7: `ryg` multiply-as-shift (`VPMADDUBSW` + `VPMADDWD` + `VPSRLQ` + `VPTERNLOGQ` +
/// `VPERMB`, 64 codes -> `8 * D` bytes per iter, `avx512_pack.h:213-242`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
unsafe fn pack_flat_ryg_avx512<const D: usize, const SHIFT: u32>(
    ranks: &[u8],
    base_rank: u8,
    gather_tab: &[u8; 64],
    out_ptr: *mut u8,
) -> usize {
    let base = _mm512_set1_epi8(base_rank as i8);
    let mask_d = _mm512_set1_epi8(((1u8 << D) - 1) as i8);
    let c0 = _mm512_set1_epi16((((1u16 << D) << 8) | 1) as i16);
    let c1 = _mm512_set1_epi32((((1u32 << (2 * D)) << 16) | 1) as i32);
    let c3 = _mm512_set1_epi64(((1u64 << (4 * D)) - 1) as i64);
    let store_mask = (1u64 << (8 * D)) - 1;
    // SAFETY: `gather_tab` is 64 bytes.
    let gather = unsafe { _mm512_loadu_si512(gather_tab.as_ptr().cast()) };
    let mut i = 0usize;
    while i + 64 <= ranks.len() {
        // SAFETY: `i + 64 <= ranks.len()`; `8 * D` output bytes lie within `ceil(len * D / 8)`.
        unsafe {
            let cb = _mm512_and_si512(
                _mm512_sub_epi8(_mm512_loadu_si512(ranks.as_ptr().add(i).cast()), base),
                mask_d,
            );
            let x = _mm512_maddubs_epi16(c0, cb);
            let x = _mm512_madd_epi16(x, c1);
            let xs = _mm512_srli_epi64::<SHIFT>(x);
            let x = _mm512_ternarylogic_epi64::<0xE4>(x, xs, c3);
            let compact = _mm512_permutexvar_epi8(gather, x);
            _mm512_mask_storeu_epi8(out_ptr.add((i * D) >> 3).cast(), store_mask, compact);
        }
        i += 64;
    }
    i
}

/// D=8: byte-aligned 64B/iter `VPSUBB` + `VMOVDQU64` (`base_rank == 0` is handled by callers).
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn pack_flat_d8_avx512(ranks: &[u8], base_rank: u8, out_ptr: *mut u8) -> usize {
    let base = _mm512_set1_epi8(base_rank as i8);
    let mut i = 0usize;
    while i + 64 <= ranks.len() {
        // SAFETY: `i + 64 <= ranks.len()` for both `ranks` and `out_ptr`.
        unsafe {
            let v = _mm512_sub_epi8(_mm512_loadu_si512(ranks.as_ptr().add(i).cast()), base);
            _mm512_storeu_si512(out_ptr.add(i).cast(), v);
        }
        i += 64;
    }
    i
}

const fn pack_compact_tab(d: usize) -> [u8; 64] {
    let mut t = [0u8; 64];
    let mut j = 0;
    while j < 8 * d {
        t[j] = ((j / d) * 8 + j % d) as u8;
        j += 1;
    }
    t
}

/// `VPERMB` indices that keep the low `D` bytes of each qword, packed together.
static PACK3_GATHER: [u8; 64] = pack_compact_tab(3);
static PACK5_GATHER: [u8; 64] = pack_compact_tab(5);
static PACK6_GATHER: [u8; 64] = pack_compact_tab(6);
static PACK7_GATHER: [u8; 64] = pack_compact_tab(7);
