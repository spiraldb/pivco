// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! `aarch64` 256-bit SVE1 (`VL = 32` bytes, e.g. AWS Graviton3 / Neoverse V1) kernels.
//!
//! Every entry point is runtime-dispatched only after verifying SVE support **and** `cntb == 32`.
//! All assembly uses strictly SVE1 instructions (no SVE2) so it runs on Neoverse V1.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_arguments
)]

use core::arch::asm;
use core::mem::MaybeUninit;

use super::neon;

/// Returns the hardware SVE vector length in bytes (`32` on 256-bit SVE such as Neoverse V1).
///
/// # Safety
/// The CPU must support SVE.
#[cfg(not(target_vendor = "apple"))]
#[target_feature(enable = "sve")]
pub(super) unsafe fn sve_vl_bytes() -> usize {
    let vl: usize;
    // SAFETY: Caller verified SVE support.
    unsafe {
        asm!(
            "cntb {vl}",
            vl = out(reg) vl,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    vl
}

#[repr(align(32))]
struct Aligned32<T>(T);

/// 64B/iter 256-bit SVE1 `merge_cst_cst` (2×32B `tbl + and + cmpne + sel + st1b`),
/// delegating `< 64`-byte tails to `neon::merge_cst_cst_neon`.
///
/// # Safety
/// The CPU must support SVE with `VL == 32` bytes, `bm.len() >= k.div_ceil(8)`, and
/// `out.len() >= k`.
#[target_feature(enable = "sve")]
pub(super) unsafe fn merge_cst_cst_sve256(
    bm: &[u8],
    k: usize,
    left_sym: u8,
    right_sym: u8,
    out: &mut [u8],
) {
    static DUP0: Aligned32<[u8; 32]> = Aligned32([
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    ]);
    static DUP1: Aligned32<[u8; 32]> = Aligned32([
        4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7,
        7, 7,
    ]);
    static BIT_MASK: Aligned32<[u8; 32]> = Aligned32([
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40,
        0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20,
        0x40, 0x80,
    ]);

    let chunks = k / 64;
    if chunks > 0 {
        let bm_ptr = bm.as_ptr();
        let out_ptr = out.as_mut_ptr();
        // SAFETY: `chunks * 64 <= k`, so `bm_ptr` has `chunks * 8` readable bytes and `out_ptr`
        // has `chunks * 64` writable bytes; `VL == 32` is verified by caller.
        unsafe {
            asm!(
                "ptrue p0.b",
                "dup z0.b, {l:w}",
                "dup z1.b, {r:w}",
                "ld1b {{z4.b}}, p0/z, [{dup0}]",
                "ld1b {{z5.b}}, p0/z, [{dup1}]",
                "ld1b {{z7.b}}, p0/z, [{bmask}]",
                "2:",
                "ldr d2, [{bm}], #8",
                "tbl z3.b, {{z2.b}}, z4.b",
                "tbl z6.b, {{z2.b}}, z5.b",
                "and z3.d, z3.d, z7.d",
                "and z6.d, z6.d, z7.d",
                "cmpne p1.b, p0/z, z3.b, #0",
                "cmpne p2.b, p0/z, z6.b, #0",
                "sel z3.b, p1, z1.b, z0.b",
                "sel z6.b, p2, z1.b, z0.b",
                "st1b {{z3.b}}, p0, [{out}]",
                "st1b {{z6.b}}, p0, [{out}, #1, mul vl]",
                "add {out}, {out}, #64",
                "subs {rem}, {rem}, #1",
                "b.ne 2b",
                bm = inout(reg) bm_ptr => _,
                out = inout(reg) out_ptr => _,
                rem = inout(reg) chunks => _,
                l = in(reg) u32::from(left_sym),
                r = in(reg) u32::from(right_sym),
                dup0 = in(reg) DUP0.0.as_ptr(),
                dup1 = in(reg) DUP1.0.as_ptr(),
                bmask = in(reg) BIT_MASK.0.as_ptr(),
                out("z0") _, out("z1") _, out("z2") _, out("z3") _,
                out("z4") _, out("z5") _, out("z6") _, out("z7") _,
                out("p0") _, out("p1") _, out("p2") _,
                options(nostack),
            );
        }
    }
    let done = chunks * 64;
    if done < k {
        // SAFETY: `done` is a multiple of 64 (8 bitmap bytes), and NEON is mandatory on aarch64.
        unsafe {
            neon::merge_cst_cst_neon(
                &bm[done >> 3..],
                k - done,
                left_sym,
                right_sym,
                &mut out[done..],
            );
        }
    }
}

const fn build_renorm_shuf8() -> [[u8; 32]; 256] {
    let mut tab = [[0xFFu8; 32]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut src = 0usize;
        let mut lane = 0usize;
        while lane < 8 {
            if (m & (1 << lane)) != 0 {
                tab[m][lane * 4] = (src * 4) as u8;
                tab[m][lane * 4 + 1] = (src * 4 + 1) as u8;
                src += 1;
            }
            lane += 1;
        }
        m += 1;
    }
    tab
}

static RENORM_SHUF8: Aligned32<[[u8; 32]; 256]> = Aligned32(build_renorm_shuf8());
static WEIGHTS8_U32: Aligned32<[u32; 8]> = Aligned32([1, 2, 4, 8, 16, 32, 64, 128]);

/// 256-bit SVE1 32-lane static byte-rANS decoder using hardware 32-bit vector gathers (`ld1w`)
/// for all 32 lanes (4 `z` registers × 8 `u32`s) and branchless `RENORM_SHUF8` renormalization.
///
/// Handles all full 32-byte stripes while `word_pos + 32 <= words.len()`, then delegates the
/// short tail (`< 32` bytes or `< 32` words remaining) to `neon::decode_byte_rans_neon`.
///
/// # Safety
/// The CPU must support SVE with `VL == 32` bytes, and `out` must be valid for `nbytes` writes.
#[cfg(target_endian = "little")]
#[target_feature(enable = "sve")]
pub(super) unsafe fn decode_byte_rans_sve256(
    states: &mut [u32; 32],
    table: &[u32; 2048],
    words: &[[u8; 2]],
    xor_mask: u8,
    rans_l: u32,
    out: *mut u8,
    nbytes: usize,
) -> Option<usize> {
    let mut base = 0usize;
    let mut word_pos = 0usize;
    let max_words = words.len();

    if nbytes >= 32 && max_words >= 32 {
        let mut out_ptr = out;
        let out_end = unsafe { out.add(nbytes - 32) };
        let w_base = words.as_ptr().cast::<u8>();
        let mut w_ptr = w_base;
        let w_limit = unsafe { w_base.add((max_words - 32) * 2) };
        // SAFETY: Loop runs only while `out_ptr <= out_end` (`>= 32` output bytes remain) and
        // `w_ptr <= w_limit` (`>= 32` input u16 words remain, so each 8-lane `ld1h` reads at most
        // 8 words within bounds); `table` has 2048 `u32`s and indices are masked with `2047`.
        unsafe {
            asm!(
                "ptrue p0.s",
                "ptrue p2.b",
                "ld1w {{z0.s}}, p0/z, [{sp}]",
                "ld1w {{z1.s}}, p0/z, [{sp}, #1, mul vl]",
                "ld1w {{z2.s}}, p0/z, [{sp}, #2, mul vl]",
                "ld1w {{z3.s}}, p0/z, [{sp}, #3, mul vl]",
                "dup z20.s, {mask2047:w}",
                "dup z21.s, {rans_l:w}",
                "dup z22.b, {xmask:w}",
                "ld1w {{z23.s}}, p0/z, [{w8}]",
                "dup z24.s, #0",
                "2:",
                // 4x hardware vector gather for 32 lanes
                "and z4.d, z0.d, z20.d",
                "and z5.d, z1.d, z20.d",
                "and z6.d, z2.d, z20.d",
                "and z7.d, z3.d, z20.d",
                "ld1w {{z4.s}}, p0/z, [{tab}, z4.s, uxtw #2]",
                "ld1w {{z5.s}}, p0/z, [{tab}, z5.s, uxtw #2]",
                "ld1w {{z6.s}}, p0/z, [{tab}, z6.s, uxtw #2]",
                "ld1w {{z7.s}}, p0/z, [{tab}, z7.s, uxtw #2]",
                // Emit 32 output bytes (low byte of each entry XOR xor_mask)
                "uzp1 z8.h, z4.h, z5.h",
                "uzp1 z9.h, z6.h, z7.h",
                "uzp1 z8.b, z8.b, z9.b",
                "eor z8.d, z8.d, z22.d",
                "st1b {{z8.b}}, p2, [{out}]",
                "add {out}, {out}, #32",
                // State step: next = bias + (s >> 11) * freq
                "lsr z0.s, z0.s, #11",
                "lsr z1.s, z1.s, #11",
                "lsr z2.s, z2.s, #11",
                "lsr z3.s, z3.s, #11",
                "lsr z10.s, z4.s, #19",
                "lsr z11.s, z5.s, #19",
                "lsr z12.s, z6.s, #19",
                "lsr z13.s, z7.s, #19",
                "lsr z4.s, z4.s, #8",
                "lsr z5.s, z5.s, #8",
                "lsr z6.s, z6.s, #8",
                "lsr z7.s, z7.s, #8",
                "and z4.d, z4.d, z20.d",
                "and z5.d, z5.d, z20.d",
                "and z6.d, z6.d, z20.d",
                "and z7.d, z7.d, z20.d",
                "mla z4.s, p0/m, z0.s, z10.s",
                "mla z5.s, p0/m, z1.s, z11.s",
                "mla z6.s, p0/m, z2.s, z12.s",
                "mla z7.s, p0/m, z3.s, z13.s",
                // Renorm group 0 (lanes 0..7)
                "cmplo p1.s, p0/z, z4.s, z21.s",
                "cntp {tmp0}, p0, p1.s",
                "sel z14.s, p1, z23.s, z24.s",
                "uaddv d14, p0, z14.s",
                "fmov {tmp1}, d14",
                "ld1h {{z15.s}}, p0/z, [{wp}]",
                "add {tmp1}, {shuf}, {tmp1}, lsl #5",
                "ld1b {{z16.b}}, p2/z, [{tmp1}]",
                "tbl z15.b, {{z15.b}}, z16.b",
                "lsl z4.s, p1/m, z4.s, #16",
                "orr z4.s, p1/m, z4.s, z15.s",
                "add {wp}, {wp}, {tmp0}, lsl #1",
                // Renorm group 1 (lanes 8..15)
                "cmplo p1.s, p0/z, z5.s, z21.s",
                "cntp {tmp0}, p0, p1.s",
                "sel z14.s, p1, z23.s, z24.s",
                "uaddv d14, p0, z14.s",
                "fmov {tmp1}, d14",
                "ld1h {{z15.s}}, p0/z, [{wp}]",
                "add {tmp1}, {shuf}, {tmp1}, lsl #5",
                "ld1b {{z16.b}}, p2/z, [{tmp1}]",
                "tbl z15.b, {{z15.b}}, z16.b",
                "lsl z5.s, p1/m, z5.s, #16",
                "orr z5.s, p1/m, z5.s, z15.s",
                "add {wp}, {wp}, {tmp0}, lsl #1",
                // Renorm group 2 (lanes 16..23)
                "cmplo p1.s, p0/z, z6.s, z21.s",
                "cntp {tmp0}, p0, p1.s",
                "sel z14.s, p1, z23.s, z24.s",
                "uaddv d14, p0, z14.s",
                "fmov {tmp1}, d14",
                "ld1h {{z15.s}}, p0/z, [{wp}]",
                "add {tmp1}, {shuf}, {tmp1}, lsl #5",
                "ld1b {{z16.b}}, p2/z, [{tmp1}]",
                "tbl z15.b, {{z15.b}}, z16.b",
                "lsl z6.s, p1/m, z6.s, #16",
                "orr z6.s, p1/m, z6.s, z15.s",
                "add {wp}, {wp}, {tmp0}, lsl #1",
                // Renorm group 3 (lanes 24..31)
                "cmplo p1.s, p0/z, z7.s, z21.s",
                "cntp {tmp0}, p0, p1.s",
                "sel z14.s, p1, z23.s, z24.s",
                "uaddv d14, p0, z14.s",
                "fmov {tmp1}, d14",
                "ld1h {{z15.s}}, p0/z, [{wp}]",
                "add {tmp1}, {shuf}, {tmp1}, lsl #5",
                "ld1b {{z16.b}}, p2/z, [{tmp1}]",
                "tbl z15.b, {{z15.b}}, z16.b",
                "lsl z7.s, p1/m, z7.s, #16",
                "orr z7.s, p1/m, z7.s, z15.s",
                "add {wp}, {wp}, {tmp0}, lsl #1",
                // Commit updated states
                "mov z0.d, z4.d",
                "mov z1.d, z5.d",
                "mov z2.d, z6.d",
                "mov z3.d, z7.d",
                "cmp {out}, {out_end}",
                "b.hi 3f",
                "cmp {wp}, {w_lim}",
                "b.ls 2b",
                "3:",
                "st1w {{z0.s}}, p0, [{sp}]",
                "st1w {{z1.s}}, p0, [{sp}, #1, mul vl]",
                "st1w {{z2.s}}, p0, [{sp}, #2, mul vl]",
                "st1w {{z3.s}}, p0, [{sp}, #3, mul vl]",
                sp = in(reg) states.as_mut_ptr(),
                tab = in(reg) table.as_ptr(),
                shuf = in(reg) RENORM_SHUF8.0.as_ptr(),
                w8 = in(reg) WEIGHTS8_U32.0.as_ptr(),
                mask2047 = in(reg) 2047u32,
                rans_l = in(reg) rans_l,
                xmask = in(reg) u32::from(xor_mask),
                out = inout(reg) out_ptr,
                out_end = in(reg) out_end,
                wp = inout(reg) w_ptr,
                w_lim = in(reg) w_limit,
                tmp0 = out(reg) _,
                tmp1 = out(reg) _,
                out("z0") _, out("z1") _, out("z2") _, out("z3") _,
                out("z4") _, out("z5") _, out("z6") _, out("z7") _,
                out("z8") _, out("z9") _, out("z10") _, out("z11") _,
                out("z12") _, out("z13") _, out("z14") _, out("z15") _,
                out("z16") _, out("z20") _, out("z21") _, out("z22") _,
                out("z23") _, out("z24") _,
                out("p0") _, out("p1") _, out("p2") _,
                options(nostack),
            );
            base = out_ptr.offset_from(out) as usize;
            word_pos = (w_ptr.offset_from(w_base) as usize) / 2;
        }
    }

    if base < nbytes {
        // SAFETY: `base < nbytes`, `word_pos <= words.len()`, NEON is mandatory on aarch64.
        let tail_words = unsafe {
            neon::decode_byte_rans_neon(
                states,
                table,
                &words[word_pos..],
                xor_mask,
                rans_l,
                out.add(base),
                nbytes - base,
            )?
        };
        word_pos += tail_words;
    }
    Some(word_pos)
}

/// 8-wide 256-bit SVE1 backward 0/1 row knapsack sweep for `solve_slot_dp` (`jcap >= 36`).
///
/// Uses non-FMA `fmul + fadd + fadd` so floating-point rounding matches scalar and NEON bit-for-bit.
///
/// # Safety
/// The CPU must support SVE with `VL == 32` bytes, `row.len() > jcap`, `prow.len() > jcap`, and
/// for each `b <= bmax` in `border`, `dpt_parity` must contain `(b + 1) * dpt_stride` floats with
/// `dpt_stride > jcap`.
#[target_feature(enable = "sve")]
pub(super) unsafe fn dp_sweep_row_sve256(
    row: &mut [f32],
    prow: &mut [MaybeUninit<u16>],
    jcap: usize,
    border: &[usize],
    bmax: usize,
    a_coeff: &[f32],
    tc1: f32,
    dpt_parity: &[f32],
    dpt_stride: usize,
) {
    debug_assert!(row.len() > jcap && prow.len() > jcap);
    prow[..=jcap].fill(MaybeUninit::new(0));
    let rp = row.as_mut_ptr();
    let pp = prow.as_mut_ptr().cast::<u16>();
    let tc1_bits = tc1.to_bits();
    let neg_inf_bits = f32::NEG_INFINITY.to_bits();

    for &b in border {
        if b > bmax {
            continue;
        }
        let jstep = 1usize << (b - 1);
        if jcap < jstep {
            continue;
        }
        let a = a_coeff[b];
        let a_bits = a.to_bits();
        let bit = 1u16 << b;
        // SAFETY: `b * dpt_stride + j` stays in `dpt_parity` for every `j <= jcap` (caller).
        let dpb = unsafe { dpt_parity.as_ptr().add(b * dpt_stride) };
        let mut end = jcap - jstep + 1;
        let vec_iters = end / 8;
        if vec_iters > 0 {
            let start0 = end - 8;
            let rp_src = unsafe { rp.add(start0) };
            let rp_dst = unsafe { rp.add(start0 + jstep) };
            let dpb_src = unsafe { dpb.add(start0) };
            let pp_src = unsafe { pp.add(start0) };
            let pp_dst = unsafe { pp.add(start0 + jstep) };
            // SAFETY: For each iteration, `rp_src..+8`, `rp_dst..+8`, `dpb_src..+8`, `pp_src..+8`,
            // and `pp_dst..+8` are in bounds; sources are loaded before destination stores,
            // preserving exact 0/1 knapsack semantics for all `jstep >= 1`.
            unsafe {
                asm!(
                    "ptrue p0.s",
                    "dup z5.s, {a:w}",
                    "dup z6.s, {tc:w}",
                    "dup z7.s, {ninf:w}",
                    "dup z8.s, {bit:w}",
                    "2:",
                    "ld1w {{z0.s}}, p0/z, [{rps}]",
                    "ld1w {{z1.s}}, p0/z, [{dpbs}]",
                    "ld1w {{z2.s}}, p0/z, [{rpd}]",
                    "ld1h {{z3.s}}, p0/z, [{pps}]",
                    "ld1h {{z4.s}}, p0/z, [{ppd}]",
                    "fmul z1.s, p0/m, z1.s, z5.s",
                    "fadd z1.s, z1.s, z0.s",
                    "fadd z1.s, z1.s, z6.s",
                    "fcmlt p1.s, p0/z, z1.s, z2.s",
                    "fcmgt p1.s, p1/z, z0.s, z7.s",
                    "sel z2.s, p1, z1.s, z2.s",
                    "st1w {{z2.s}}, p0, [{rpd}]",
                    "orr z3.d, z3.d, z8.d",
                    "sel z4.s, p1, z3.s, z4.s",
                    "st1h {{z4.s}}, p0, [{ppd}]",
                    "sub {rps}, {rps}, #32",
                    "sub {rpd}, {rpd}, #32",
                    "sub {dpbs}, {dpbs}, #32",
                    "sub {pps}, {pps}, #16",
                    "sub {ppd}, {ppd}, #16",
                    "subs {rem}, {rem}, #1",
                    "b.ne 2b",
                    rps = inout(reg) rp_src => _,
                    rpd = inout(reg) rp_dst => _,
                    dpbs = inout(reg) dpb_src => _,
                    pps = inout(reg) pp_src => _,
                    ppd = inout(reg) pp_dst => _,
                    rem = inout(reg) vec_iters => _,
                    a = in(reg) a_bits,
                    tc = in(reg) tc1_bits,
                    ninf = in(reg) neg_inf_bits,
                    bit = in(reg) u32::from(bit),
                    out("z0") _, out("z1") _, out("z2") _, out("z3") _, out("z4") _,
                    out("z5") _, out("z6") _, out("z7") _, out("z8") _,
                    out("p0") _, out("p1") _,
                    options(nostack),
                );
            }
            end -= vec_iters * 8;
        }
        while end > 0 {
            end -= 1;
            // SAFETY: `end < jcap - jstep + 1`, so `end` and `end + jstep` are in bounds.
            unsafe {
                let src = *rp.add(end);
                if src.is_finite() {
                    let cand = (src + a * *dpb.add(end)) + tc1;
                    let dst_ptr = rp.add(end + jstep);
                    if cand < *dst_ptr {
                        *dst_ptr = cand;
                        *pp.add(end + jstep) = *pp.add(end) | bit;
                    }
                }
            }
        }
    }
}
