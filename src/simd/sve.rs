// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! `aarch64` 256-bit SVE1 (`VL = 32` bytes, e.g. AWS Graviton3 / Neoverse V1) flat-code unpackers.
//!
//! Every entry point is runtime-dispatched only after verifying SVE support **and** `cntb == 32`.
//! All assembly uses strictly SVE1 instructions (no SVE2) so it runs on Neoverse V1.

use core::arch::asm;

use super::neon;

/// Returns the current thread's SVE vector length in bytes (`32` on 256-bit SVE such as Neoverse V1).
///
/// # Safety
/// The CPU must support SVE.
#[cfg(not(target_vendor = "apple"))]
#[target_feature(enable = "sve")]
pub(super) unsafe fn sve_vl_bytes() -> usize {
    let vl: usize;
    // SAFETY: Caller verified SVE support. Omit `pure` so the compiler does not hoist `cntb`
    // across calls (such as `prctl(PR_SVE_SET_VL, ...)`) that can change the thread's VL.
    unsafe {
        asm!(
            "cntb {vl}",
            vl = out(reg) vl,
            options(nomem, nostack, preserves_flags),
        );
    }
    vl
}

#[repr(align(32))]
struct Aligned32<T>(T);

/// 128B/iter 256-bit SVE1 `Flat(2)` unpack (`ld1b + 4x tbl + st4b`).
///
/// # Safety
/// The CPU must support SVE with `VL == 32` bytes, `packed.len() >= (len * 2).div_ceil(8)`, and
/// `out.len() >= len`.
#[target_feature(enable = "sve")]
pub(super) unsafe fn unpack_flat_d2_sve256(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    let chunks = len / 128;
    if chunks > 0 {
        let mut tab_lo = [0u8; 32];
        let mut tab_hi = [0u8; 32];
        for i in 0..16 {
            tab_lo[i] = c2s[i & 3];
            tab_hi[i] = c2s[(i >> 2) & 3];
        }
        let p_ptr = packed.as_ptr();
        let out_ptr = out.as_mut_ptr();
        // SAFETY: `chunks * 128 <= len`, so `p_ptr` has `chunks * 32` readable bytes and `out_ptr`
        // has `chunks * 128` writable bytes; `VL == 32`.
        unsafe {
            asm!(
                "ptrue p0.b",
                "ld1b {{z0.b}}, p0/z, [{tlo}]",
                "ld1b {{z1.b}}, p0/z, [{thi}]",
                "dup z2.b, #0x0f",
                "2:",
                "ld1b {{z3.b}}, p0/z, [{p}]",
                "add {p}, {p}, #32",
                "and z4.d, z3.d, z2.d",
                "lsr z5.b, z3.b, #4",
                "tbl z6.b, {{z0.b}}, z4.b",
                "tbl z7.b, {{z1.b}}, z4.b",
                "tbl z8.b, {{z0.b}}, z5.b",
                "tbl z9.b, {{z1.b}}, z5.b",
                "st4b {{z6.b, z7.b, z8.b, z9.b}}, p0, [{out}]",
                "add {out}, {out}, #128",
                "subs {rem}, {rem}, #1",
                "b.ne 2b",
                p = inout(reg) p_ptr => _,
                out = inout(reg) out_ptr => _,
                rem = inout(reg) chunks => _,
                tlo = in(reg) tab_lo.as_ptr(),
                thi = in(reg) tab_hi.as_ptr(),
                out("z0") _, out("z1") _, out("z2") _, out("z3") _, out("z4") _,
                out("z5") _, out("z6") _, out("z7") _, out("z8") _, out("z9") _,
                out("p0") _,
                options(nostack),
            );
        }
    }
    let done = chunks * 128;
    if done < len {
        // SAFETY: `done` is a multiple of 128 (32 packed bytes), and NEON is mandatory on aarch64.
        unsafe {
            neon::unpack_flat_d2_neon(len - done, &packed[done >> 2..], c2s, &mut out[done..]);
        }
    }
}

/// 64B/iter 256-bit SVE1 `Flat(3)` unpack (`PAIR6 + trn1.b + 2x single-reg tbl + st2b`).
///
/// # Safety
/// The CPU must support SVE with `VL == 32` bytes, `packed.len() >= (len * 3).div_ceil(8)`, and
/// `out.len() >= len`.
#[target_feature(enable = "sve")]
pub(super) unsafe fn unpack_flat_d3_sve256(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    static SHUF: Aligned32<[u8; 32]> = Aligned32([
        0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11, 12, 13, 13, 14, 15, 16, 16, 17, 18, 19,
        19, 20, 21, 22, 22, 23,
    ]);
    static RSH_LO: Aligned32<[u16; 16]> =
        Aligned32([0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4]);
    static RSH_HI: Aligned32<[u16; 16]> =
        Aligned32([6, 10, 6, 10, 6, 10, 6, 10, 6, 10, 6, 10, 6, 10, 6, 10]);

    // Each iteration reads 32 bytes and advances by 24 bytes (64 symbols).
    let chunks = if packed.len() >= 32 {
        (len / 64).min((packed.len() - 32) / 24 + 1)
    } else {
        0
    };
    if chunks > 0 {
        let p_ptr = packed.as_ptr();
        let out_ptr = out.as_mut_ptr();
        // SAFETY: For every iteration `k < chunks`, `24 * k + 32 <= packed.len()` and
        // `64 * (k + 1) <= len`; `c2s` has 64 bytes (`>= 32`), `VL == 32`.
        unsafe {
            asm!(
                "ptrue p0.b",
                "ld1b {{z0.b}}, p0/z, [{c2s}]",
                "ld1b {{z1.b}}, p0/z, [{shuf}]",
                "ld1h {{z2.h}}, p0/z, [{rlo}]",
                "ld1h {{z3.h}}, p0/z, [{rhi}]",
                "dup z4.b, #7",
                "2:",
                "ld1b {{z5.b}}, p0/z, [{p}]",
                "add {p}, {p}, #24",
                "tbl z5.b, {{z5.b}}, z1.b",
                "movprfx z6, z5",
                "lsr z6.h, p0/m, z6.h, z2.h",
                "lsr z5.h, p0/m, z5.h, z3.h",
                "trn1 z6.b, z6.b, z5.b",
                "and z7.d, z6.d, z4.d",
                "lsr z6.b, z6.b, #3",
                "and z6.d, z6.d, z4.d",
                "tbl z7.b, {{z0.b}}, z7.b",
                "tbl z8.b, {{z0.b}}, z6.b",
                "st2b {{z7.b, z8.b}}, p0, [{out}]",
                "add {out}, {out}, #64",
                "subs {rem}, {rem}, #1",
                "b.ne 2b",
                p = inout(reg) p_ptr => _,
                out = inout(reg) out_ptr => _,
                rem = inout(reg) chunks => _,
                c2s = in(reg) c2s.as_ptr(),
                shuf = in(reg) SHUF.0.as_ptr(),
                rlo = in(reg) RSH_LO.0.as_ptr(),
                rhi = in(reg) RSH_HI.0.as_ptr(),
                out("z0") _, out("z1") _, out("z2") _, out("z3") _, out("z4") _,
                out("z5") _, out("z6") _, out("z7") _, out("z8") _,
                out("p0") _,
                options(nostack),
            );
        }
    }
    let done = chunks * 64;
    if done < len {
        // SAFETY: `done` is a multiple of 64 (`chunks * 24` packed bytes), NEON is mandatory.
        unsafe {
            neon::unpack_flat_d3_neon(len - done, &packed[chunks * 24..], c2s, &mut out[done..]);
        }
    }
}

/// 128B/iter (2×64B) 256-bit SVE1 `Flat(4)` unpack (`2x (ld1b + 2x tbl + st2b)`).
///
/// # Safety
/// The CPU must support SVE with `VL == 32` bytes, `packed.len() >= len.div_ceil(2)`, and
/// `out.len() >= len`.
#[target_feature(enable = "sve")]
pub(super) unsafe fn unpack_flat_d4_sve256(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    let chunks2 = len / 128;
    if chunks2 > 0 {
        let p_ptr = packed.as_ptr();
        let out_ptr = out.as_mut_ptr();
        // SAFETY: `chunks2 * 128 <= len`, so `p_ptr` has `chunks2 * 64` readable bytes and `out_ptr`
        // has `chunks2 * 128` writable bytes; `c2s` has 64 bytes (`>= 32`), `VL == 32`.
        unsafe {
            asm!(
                "ptrue p0.b",
                "ld1b {{z0.b}}, p0/z, [{c2s}]",
                "dup z1.b, #0x0f",
                "2:",
                "ld1b {{z2.b}}, p0/z, [{p}]",
                "ld1b {{z6.b}}, p0/z, [{p}, #1, mul vl]",
                "add {p}, {p}, #64",
                "and z3.d, z2.d, z1.d",
                "and z7.d, z6.d, z1.d",
                "lsr z2.b, z2.b, #4",
                "lsr z6.b, z6.b, #4",
                "tbl z4.b, {{z0.b}}, z3.b",
                "tbl z5.b, {{z0.b}}, z2.b",
                "tbl z8.b, {{z0.b}}, z7.b",
                "tbl z9.b, {{z0.b}}, z6.b",
                "st2b {{z4.b, z5.b}}, p0, [{out}]",
                "add {out}, {out}, #64",
                "st2b {{z8.b, z9.b}}, p0, [{out}]",
                "add {out}, {out}, #64",
                "subs {rem}, {rem}, #1",
                "b.ne 2b",
                p = inout(reg) p_ptr => _,
                out = inout(reg) out_ptr => _,
                rem = inout(reg) chunks2 => _,
                c2s = in(reg) c2s.as_ptr(),
                out("z0") _, out("z1") _, out("z2") _, out("z3") _, out("z4") _,
                out("z5") _, out("z6") _, out("z7") _, out("z8") _, out("z9") _,
                out("p0") _,
                options(nostack),
            );
        }
    }
    let done = chunks2 * 128;
    if done < len {
        // SAFETY: `done` is a multiple of 128 (64 packed bytes), NEON is mandatory.
        unsafe {
            neon::unpack_flat_d4_neon(len - done, &packed[done >> 1..], c2s, &mut out[done..]);
        }
    }
}

const fn build_flat_tables(d: usize) -> ([u8; 32], [u8; 32], [u16; 16], [u16; 16]) {
    let mut shuf_ev = [0u8; 32];
    let mut shuf_od = [0u8; 32];
    let mut rsh_ev = [0u16; 16];
    let mut rsh_od = [0u16; 16];
    let mut lane = 0usize;
    while lane < 16 {
        let i_ev = lane * 2;
        let b_ev = (i_ev * d) >> 3;
        shuf_ev[lane * 2] = b_ev as u8;
        shuf_ev[lane * 2 + 1] = (b_ev + 1) as u8;
        rsh_ev[lane] = ((i_ev * d) & 7) as u16;

        let i_od = lane * 2 + 1;
        let b_od = (i_od * d) >> 3;
        shuf_od[lane * 2] = b_od as u8;
        shuf_od[lane * 2 + 1] = (b_od + 1) as u8;
        rsh_od[lane] = ((i_od * d) & 7) as u16;
        lane += 1;
    }
    (shuf_ev, shuf_od, rsh_ev, rsh_od)
}

/// 64B/iter (2×32B) 256-bit SVE1 `Flat(5)` unpack (single-register 32-byte `tbl`).
///
/// # Safety
/// The CPU must support SVE with `VL == 32` bytes, `packed.len() >= (len * 5).div_ceil(8)`, and
/// `out.len() >= len`.
#[target_feature(enable = "sve")]
pub(super) unsafe fn unpack_flat_d5_sve256(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    const TABS: ([u8; 32], [u8; 32], [u16; 16], [u16; 16]) = build_flat_tables(5);
    static SHUF_EV: Aligned32<[u8; 32]> = Aligned32(TABS.0);
    static SHUF_OD: Aligned32<[u8; 32]> = Aligned32(TABS.1);
    static RSH_EV: Aligned32<[u16; 16]> = Aligned32(TABS.2);
    static RSH_OD: Aligned32<[u16; 16]> = Aligned32(TABS.3);

    let chunks2 = if packed.len() >= 52 {
        (len / 64).min((packed.len() - 52) / 40 + 1)
    } else {
        0
    };
    if chunks2 > 0 {
        let p_ptr = packed.as_ptr();
        let out_ptr = out.as_mut_ptr();
        // SAFETY: For every iteration `k < chunks2`, `40 * k + 52 <= packed.len()` and
        // `64 * (k + 1) <= len`; `c2s` has 64 bytes (`>= 32`), `VL == 32`.
        unsafe {
            asm!(
                "ptrue p0.b",
                "ld1b {{z0.b}}, p0/z, [{c2s}]",
                "ld1b {{z1.b}}, p0/z, [{sev}]",
                "ld1b {{z2.b}}, p0/z, [{sod}]",
                "ld1h {{z3.h}}, p0/z, [{rev}]",
                "ld1h {{z4.h}}, p0/z, [{rod}]",
                "dup z5.b, #0x1f",
                "2:",
                "ld1b {{z6.b}}, p0/z, [{p}]",
                "add {p1}, {p}, #20",
                "ld1b {{z8.b}}, p0/z, [{p1}]",
                "add {p}, {p}, #40",
                "tbl z7.b, {{z6.b}}, z1.b",
                "tbl z9.b, {{z8.b}}, z1.b",
                "tbl z6.b, {{z6.b}}, z2.b",
                "tbl z8.b, {{z8.b}}, z2.b",
                "lsr z7.h, p0/m, z7.h, z3.h",
                "lsr z9.h, p0/m, z9.h, z3.h",
                "lsr z6.h, p0/m, z6.h, z4.h",
                "lsr z8.h, p0/m, z8.h, z4.h",
                "trn1 z7.b, z7.b, z6.b",
                "trn1 z9.b, z9.b, z8.b",
                "and z7.d, z7.d, z5.d",
                "and z9.d, z9.d, z5.d",
                "tbl z7.b, {{z0.b}}, z7.b",
                "tbl z9.b, {{z0.b}}, z9.b",
                "st1b {{z7.b}}, p0, [{out}]",
                "st1b {{z9.b}}, p0, [{out}, #1, mul vl]",
                "add {out}, {out}, #64",
                "subs {rem}, {rem}, #1",
                "b.ne 2b",
                p = inout(reg) p_ptr => _,
                p1 = out(reg) _,
                out = inout(reg) out_ptr => _,
                rem = inout(reg) chunks2 => _,
                c2s = in(reg) c2s.as_ptr(),
                sev = in(reg) SHUF_EV.0.as_ptr(),
                sod = in(reg) SHUF_OD.0.as_ptr(),
                rev = in(reg) RSH_EV.0.as_ptr(),
                rod = in(reg) RSH_OD.0.as_ptr(),
                out("z0") _, out("z1") _, out("z2") _, out("z3") _, out("z4") _,
                out("z5") _, out("z6") _, out("z7") _, out("z8") _, out("z9") _,
                out("p0") _,
                options(nostack),
            );
        }
    }
    let done = chunks2 * 64;
    if done < len {
        // SAFETY: `done` is a multiple of 64 (`chunks2 * 40` packed bytes), NEON is mandatory.
        unsafe {
            neon::unpack_flat_d5_neon(len - done, &packed[chunks2 * 40..], c2s, &mut out[done..]);
        }
    }
}

/// 64B/iter (2×32B) 256-bit SVE1 `Flat(6)` unpack (2 single-register 32-byte `tbl`s vs NEON `vqtbl4q`).
///
/// # Safety
/// The CPU must support SVE with `VL == 32` bytes, `packed.len() >= (len * 6).div_ceil(8)`, and
/// `out.len() >= len`.
#[target_feature(enable = "sve")]
pub(super) unsafe fn unpack_flat_d6_sve256(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 64],
    out: &mut [u8],
) {
    const TABS: ([u8; 32], [u8; 32], [u16; 16], [u16; 16]) = build_flat_tables(6);
    static SHUF_EV: Aligned32<[u8; 32]> = Aligned32(TABS.0);
    static SHUF_OD: Aligned32<[u8; 32]> = Aligned32(TABS.1);
    static RSH_EV: Aligned32<[u16; 16]> = Aligned32(TABS.2);
    static RSH_OD: Aligned32<[u16; 16]> = Aligned32(TABS.3);

    let chunks2 = if packed.len() >= 56 {
        (len / 64).min((packed.len() - 56) / 48 + 1)
    } else {
        0
    };
    if chunks2 > 0 {
        let p_ptr = packed.as_ptr();
        let out_ptr = out.as_mut_ptr();
        // SAFETY: For every iteration `k < chunks2`, `48 * k + 56 <= packed.len()` and
        // `64 * (k + 1) <= len`; `c2s` has 64 bytes (`2 * 32`), `VL == 32`.
        unsafe {
            asm!(
                "ptrue p0.b",
                "ld1b {{z0.b}}, p0/z, [{c2s}]",
                "ld1b {{z1.b}}, p0/z, [{c2s}, #1, mul vl]",
                "ld1b {{z2.b}}, p0/z, [{sev}]",
                "ld1b {{z3.b}}, p0/z, [{sod}]",
                "ld1h {{z4.h}}, p0/z, [{rev}]",
                "ld1h {{z5.h}}, p0/z, [{rod}]",
                "dup z6.b, #0x3f",
                "2:",
                "ld1b {{z7.b}}, p0/z, [{p}]",
                "add {p1}, {p}, #24",
                "ld1b {{z10.b}}, p0/z, [{p1}]",
                "add {p}, {p}, #48",
                "tbl z8.b, {{z7.b}}, z2.b",
                "tbl z11.b, {{z10.b}}, z2.b",
                "tbl z7.b, {{z7.b}}, z3.b",
                "tbl z10.b, {{z10.b}}, z3.b",
                "lsr z8.h, p0/m, z8.h, z4.h",
                "lsr z11.h, p0/m, z11.h, z4.h",
                "lsr z7.h, p0/m, z7.h, z5.h",
                "lsr z10.h, p0/m, z10.h, z5.h",
                "trn1 z8.b, z8.b, z7.b",
                "trn1 z11.b, z11.b, z10.b",
                "and z8.d, z8.d, z6.d",
                "and z11.d, z11.d, z6.d",
                "tbl z9.b, {{z0.b}}, z8.b",
                "tbl z12.b, {{z0.b}}, z11.b",
                "sub z8.b, z8.b, #32",
                "sub z11.b, z11.b, #32",
                "tbl z8.b, {{z1.b}}, z8.b",
                "tbl z11.b, {{z1.b}}, z11.b",
                "orr z9.d, z9.d, z8.d",
                "orr z12.d, z12.d, z11.d",
                "st1b {{z9.b}}, p0, [{out}]",
                "st1b {{z12.b}}, p0, [{out}, #1, mul vl]",
                "add {out}, {out}, #64",
                "subs {rem}, {rem}, #1",
                "b.ne 2b",
                p = inout(reg) p_ptr => _,
                p1 = out(reg) _,
                out = inout(reg) out_ptr => _,
                rem = inout(reg) chunks2 => _,
                c2s = in(reg) c2s.as_ptr(),
                sev = in(reg) SHUF_EV.0.as_ptr(),
                sod = in(reg) SHUF_OD.0.as_ptr(),
                rev = in(reg) RSH_EV.0.as_ptr(),
                rod = in(reg) RSH_OD.0.as_ptr(),
                out("z0") _, out("z1") _, out("z2") _, out("z3") _, out("z4") _,
                out("z5") _, out("z6") _, out("z7") _, out("z8") _, out("z9") _,
                out("z10") _, out("z11") _, out("z12") _,
                out("p0") _,
                options(nostack),
            );
        }
    }
    let done = chunks2 * 64;
    if done < len {
        // SAFETY: `done` is a multiple of 64 (`chunks2 * 48` packed bytes), NEON is mandatory.
        unsafe {
            neon::unpack_flat_d6_neon(len - done, &packed[chunks2 * 48..], c2s, &mut out[done..]);
        }
    }
}

/// 64B/iter (2×32B) 256-bit SVE1 `Flat(7)` unpack (4 single-register 32-byte `tbl`s vs NEON `2x vqtbl4q`).
///
/// # Safety
/// The CPU must support SVE with `VL == 32` bytes, `packed.len() >= (len * 7).div_ceil(8)`, and
/// `out.len() >= len`.
#[target_feature(enable = "sve")]
pub(super) unsafe fn unpack_flat_d7_sve256(
    len: usize,
    packed: &[u8],
    c2s: &[u8; 256],
    out: &mut [u8],
) {
    const TABS: ([u8; 32], [u8; 32], [u16; 16], [u16; 16]) = build_flat_tables(7);
    static SHUF_EV: Aligned32<[u8; 32]> = Aligned32(TABS.0);
    static SHUF_OD: Aligned32<[u8; 32]> = Aligned32(TABS.1);
    static RSH_EV: Aligned32<[u16; 16]> = Aligned32(TABS.2);
    static RSH_OD: Aligned32<[u16; 16]> = Aligned32(TABS.3);

    let chunks2 = if packed.len() >= 60 {
        (len / 64).min((packed.len() - 60) / 56 + 1)
    } else {
        0
    };
    if chunks2 > 0 {
        let p_ptr = packed.as_ptr();
        let out_ptr = out.as_mut_ptr();
        // SAFETY: For every iteration `k < chunks2`, `56 * k + 60 <= packed.len()` and
        // `64 * (k + 1) <= len`; `c2s` has 256 bytes (`>= 128`), `VL == 32`.
        unsafe {
            asm!(
                "ptrue p0.b",
                "ld1b {{z0.b}}, p0/z, [{c2s}]",
                "ld1b {{z1.b}}, p0/z, [{c2s}, #1, mul vl]",
                "ld1b {{z2.b}}, p0/z, [{c2s}, #2, mul vl]",
                "ld1b {{z3.b}}, p0/z, [{c2s}, #3, mul vl]",
                "ld1b {{z4.b}}, p0/z, [{sev}]",
                "ld1b {{z5.b}}, p0/z, [{sod}]",
                "ld1h {{z6.h}}, p0/z, [{rev}]",
                "ld1h {{z7.h}}, p0/z, [{rod}]",
                "dup z8.b, #0x7f",
                "2:",
                "ld1b {{z9.b}}, p0/z, [{p}]",
                "add {p1}, {p}, #28",
                "ld1b {{z14.b}}, p0/z, [{p1}]",
                "add {p}, {p}, #56",
                "tbl z10.b, {{z9.b}}, z4.b",
                "tbl z15.b, {{z14.b}}, z4.b",
                "tbl z9.b, {{z9.b}}, z5.b",
                "tbl z14.b, {{z14.b}}, z5.b",
                "lsr z10.h, p0/m, z10.h, z6.h",
                "lsr z15.h, p0/m, z15.h, z6.h",
                "lsr z9.h, p0/m, z9.h, z7.h",
                "lsr z14.h, p0/m, z14.h, z7.h",
                "trn1 z10.b, z10.b, z9.b",
                "trn1 z15.b, z15.b, z14.b",
                "and z10.d, z10.d, z8.d",
                "and z15.d, z15.d, z8.d",
                "tbl z11.b, {{z0.b}}, z10.b",
                "tbl z16.b, {{z0.b}}, z15.b",
                "sub z10.b, z10.b, #32",
                "sub z15.b, z15.b, #32",
                "tbl z12.b, {{z1.b}}, z10.b",
                "tbl z17.b, {{z1.b}}, z15.b",
                "sub z10.b, z10.b, #32",
                "sub z15.b, z15.b, #32",
                "tbl z13.b, {{z2.b}}, z10.b",
                "tbl z18.b, {{z2.b}}, z15.b",
                "sub z10.b, z10.b, #32",
                "sub z15.b, z15.b, #32",
                "tbl z10.b, {{z3.b}}, z10.b",
                "tbl z15.b, {{z3.b}}, z15.b",
                "orr z11.d, z11.d, z12.d",
                "orr z16.d, z16.d, z17.d",
                "orr z13.d, z13.d, z10.d",
                "orr z18.d, z18.d, z15.d",
                "orr z11.d, z11.d, z13.d",
                "orr z16.d, z16.d, z18.d",
                "st1b {{z11.b}}, p0, [{out}]",
                "st1b {{z16.b}}, p0, [{out}, #1, mul vl]",
                "add {out}, {out}, #64",
                "subs {rem}, {rem}, #1",
                "b.ne 2b",
                p = inout(reg) p_ptr => _,
                p1 = out(reg) _,
                out = inout(reg) out_ptr => _,
                rem = inout(reg) chunks2 => _,
                c2s = in(reg) c2s.as_ptr(),
                sev = in(reg) SHUF_EV.0.as_ptr(),
                sod = in(reg) SHUF_OD.0.as_ptr(),
                rev = in(reg) RSH_EV.0.as_ptr(),
                rod = in(reg) RSH_OD.0.as_ptr(),
                out("z0") _, out("z1") _, out("z2") _, out("z3") _, out("z4") _,
                out("z5") _, out("z6") _, out("z7") _, out("z8") _, out("z9") _,
                out("z10") _, out("z11") _, out("z12") _, out("z13") _, out("z14") _,
                out("z15") _, out("z16") _, out("z17") _, out("z18") _,
                out("p0") _,
                options(nostack),
            );
        }
    }
    let done = chunks2 * 64;
    if done < len {
        // SAFETY: `done` is a multiple of 64 (`chunks2 * 56` packed bytes), NEON is mandatory.
        unsafe {
            neon::unpack_flat_d7_neon(len - done, &packed[chunks2 * 56..], c2s, &mut out[done..]);
        }
    }
}
