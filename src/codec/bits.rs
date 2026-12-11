// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! LSB-first bit packing into an uninitialized output slice, one `u64` word at a time.

#![expect(clippy::cast_possible_truncation)]

use core::mem::MaybeUninit;

use crate::error::Result;
use crate::error::pivco_ensure_eq;
use crate::simd::pack_bytes01_words;

/// Writes LSB-first packed bits into a possibly uninitialized byte buffer, one `u64` word at a
/// time.
pub(crate) struct PackedBits<'a> {
    out: &'a mut [MaybeUninit<u8>],
    written: usize,
    acc: u64,
    acc_bits: u32,
}

#[inline]
fn write_word(dst: &mut [MaybeUninit<u8>], word: u64) {
    for (d, b) in dst.iter_mut().zip(word.to_le_bytes()) {
        d.write(b);
    }
}

impl<'a> PackedBits<'a> {
    #[inline]
    pub(crate) const fn new(out: &'a mut [MaybeUninit<u8>]) -> Self {
        Self {
            out,
            written: 0,
            acc: 0,
            acc_bits: 0,
        }
    }

    #[inline]
    pub(crate) fn push_bit(&mut self, bit: bool) {
        self.acc |= u64::from(bit) << self.acc_bits;
        self.acc_bits += 1;
        if self.acc_bits == 64 {
            write_word(&mut self.out[self.written..self.written + 8], self.acc);
            self.written += 8;
            self.acc = 0;
            self.acc_bits = 0;
        }
    }

    /// Appends `words` whole words, the `w`th being `word_at(w)`.
    #[inline]
    fn push_words(&mut self, words: usize, mut word_at: impl FnMut(usize) -> u64) {
        debug_assert!(words == 0 || self.acc_bits == 0);
        let dst = &mut self.out[self.written..self.written + words * 8];
        for (w, d) in dst.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            write_word(d, word_at(w));
        }
        self.written += words * 8;
    }

    /// Appends one bit per byte of `bytes01` (each `0` or `1`), xor-ed with `negate`.
    #[inline]
    pub(crate) fn push_bytes01(&mut self, bytes01: &[u8], negate: bool) {
        let mut i = 0usize;
        while self.acc_bits != 0 && i < bytes01.len() {
            self.push_bit((bytes01[i] != 0) ^ negate);
            i += 1;
        }
        let xor = if negate { !0u64 } else { 0 };
        let (chunks, tail) = bytes01[i..].as_chunks::<64>();
        let dst = &mut self.out[self.written..self.written + chunks.len() * 8];
        pack_bytes01_words(chunks, xor, dst.as_chunks_mut::<8>().0);
        self.written += chunks.len() * 8;
        for &b in tail {
            self.push_bit((b != 0) ^ negate);
        }
    }

    #[inline]
    pub(crate) const fn is_byte_aligned(&self) -> bool {
        self.acc_bits == 0
    }

    /// Exposes the next `nbytes` uninitialized output bytes for direct writing when byte-aligned,
    /// advancing the cursor only if `f` succeeds.
    #[inline]
    pub(crate) fn write_aligned_bytes<E>(
        &mut self,
        nbytes: usize,
        f: impl FnOnce(&mut [MaybeUninit<u8>]) -> core::result::Result<(), E>,
    ) -> core::result::Result<(), E> {
        debug_assert!(self.acc_bits == 0);
        let dst = &mut self.out[self.written..self.written + nbytes];
        f(dst)?;
        self.written += nbytes;
        Ok(())
    }

    /// Appends `n` packed LSB-first bits from `bm`, xor-ed with `invert`.
    #[inline]
    pub(crate) fn push_packed_bits(&mut self, bm: &[u8], n: usize, invert: bool) {
        let full_words = n / 64;
        let xor = if invert { !0u64 } else { 0 };
        let (words, _) = bm[..full_words * 8].as_chunks::<8>();
        let rem = n & 63;

        if self.acc_bits == 0 {
            let dst = &mut self.out[self.written..self.written + full_words * 8];
            if invert {
                for (d, w) in dst.as_chunks_mut::<8>().0.iter_mut().zip(words) {
                    write_word(d, u64::from_le_bytes(*w) ^ !0u64);
                }
            } else {
                for (d, b) in dst.iter_mut().zip(&bm[..full_words * 8]) {
                    d.write(*b);
                }
            }
            self.written += full_words * 8;
            if rem > 0 {
                let tail_bytes = rem.div_ceil(8);
                let mut buf = [0u8; 8];
                buf[..tail_bytes].copy_from_slice(&bm[full_words * 8..full_words * 8 + tail_bytes]);
                let mask = (1u64 << rem) - 1;
                self.acc = (u64::from_le_bytes(buf) ^ xor) & mask;
                self.acc_bits = rem as u32;
            }
            return;
        }

        let shift = self.acc_bits;
        let inv_shift = 64 - shift;
        let mut acc = self.acc;
        let dst = &mut self.out[self.written..self.written + full_words * 8];
        for (d, w) in dst.as_chunks_mut::<8>().0.iter_mut().zip(words) {
            let word = u64::from_le_bytes(*w) ^ xor;
            write_word(d, acc | (word << shift));
            acc = word >> inv_shift;
        }
        self.written += full_words * 8;
        self.acc = acc;

        if rem > 0 {
            let tail_bytes = rem.div_ceil(8);
            let mut buf = [0u8; 8];
            buf[..tail_bytes].copy_from_slice(&bm[full_words * 8..full_words * 8 + tail_bytes]);
            let mask = (1u64 << rem) - 1;
            let tail = (u64::from_le_bytes(buf) ^ xor) & mask;
            self.acc |= tail << shift;
            let total_bits = shift + rem as u32;
            if total_bits >= 64 {
                write_word(&mut self.out[self.written..self.written + 8], self.acc);
                self.written += 8;
                self.acc = tail >> inv_shift;
                self.acc_bits = total_bits - 64;
            } else {
                self.acc_bits = total_bits;
            }
        }
    }

    /// Appends `n` copies of `bit`.
    #[inline]
    pub(crate) fn push_const(&mut self, mut n: usize, bit: bool) {
        while self.acc_bits != 0 && n > 0 {
            self.push_bit(bit);
            n -= 1;
        }
        let word = if bit { !0u64 } else { 0 };
        self.push_words(n / 64, |_| word);
        for _ in 0..n % 64 {
            self.push_bit(bit);
        }
    }

    /// Flushes the partial word, leaving bits past the last pushed one cleared, and checks that
    /// every byte of the buffer was written.
    #[inline]
    pub(crate) fn finish(self) -> Result<()> {
        let trailing = (self.acc_bits as usize).div_ceil(8);
        let bytes = self.acc.to_le_bytes();
        for (d, &b) in self.out[self.written..self.written + trailing]
            .iter_mut()
            .zip(&bytes)
        {
            d.write(b);
        }
        pivco_ensure_eq!(
            self.written + trailing,
            self.out.len(),
            "Predicate wrote {} of {} bitmask bytes",
            self.written + trailing,
            self.out.len()
        );
        Ok(())
    }
}
