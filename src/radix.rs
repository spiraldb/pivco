// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Experimental grouping for small byte alphabets. Enable the `radix` feature.
//!
//! The wrapper stores the original row count (little-endian u64), alphabet size
//! (one byte, zero means 256 for nonempty inputs), group width (one byte), and
//! sorted alphabet. An ordinary Pivco container follows. Its positions, block
//! sizes and predicates refer to whole groups. The first row of a group is the
//! least significant digit. Missing digits in the final group are zero.
//!
//! ```
//! use pivco::{ByteOptions, radix};
//! let input = b"ACGNTACG";
//! let encoded = radix::compress(input, None, ByteOptions::pha())?;
//! let mut output = [0; 8];
//! radix::decompress_into(&encoded, &mut output)?;
//! assert_eq!(&output, input);
//! # Ok::<(), pivco::Error>(())
//! ```

use alloc::vec::Vec;

use crate::error::{pivco_ensure, pivco_err};
use crate::{ByteOptions, BytesView, Result, compress_bytes_into, histogram};

fn max_width(radix: usize) -> u8 {
    if radix < 2 {
        return 1;
    }
    let mut width = 1;
    let mut codes = radix;
    while codes * radix <= 256 {
        width += 1;
        codes *= radix;
    }
    width
}

/// Assigns dense IDs in byte order and packs consecutive IDs into byte codes.
/// `None` selects the largest group that fits in a byte (one row for empty or
/// constant input). A wider group need not yield a smaller compressed result.
pub fn compress(input: &[u8], width: Option<u8>, options: ByteOptions) -> Result<Vec<u8>> {
    let counts = histogram(input);
    let alphabet: Vec<_> = (0..=u8::MAX).filter(|&b| counts[b as usize] != 0).collect();
    let radix = alphabet.len();
    let max = max_width(radix);
    let width = width.unwrap_or(max);
    pivco_ensure!((1..=max).contains(&width), "invalid radix group width");

    let mut ids = [0; 256];
    for (id, &symbol) in alphabet.iter().enumerate() {
        ids[symbol as usize] = id;
    }
    let codes: Vec<_> = input
        .chunks(usize::from(width))
        .map(|group| {
            group
                .iter()
                .rev()
                .fold(0, |code, &b| code * radix + ids[b as usize]) as u8
        })
        .collect();

    let mut encoded = Vec::new();
    encoded.extend_from_slice(&(input.len() as u64).to_le_bytes());
    encoded.push(radix as u8);
    encoded.push(width);
    encoded.extend_from_slice(&alphabet);
    compress_bytes_into(&codes, options, &mut encoded)?;
    Ok(encoded)
}

/// Restores the original bytes. The output length must match the original row
/// count. On error the output may have been partially written.
pub fn decompress_into(encoded: &[u8], output: &mut [u8]) -> Result<()> {
    let (header, rest) = encoded
        .split_first_chunk::<10>()
        .ok_or_else(|| pivco_err!("truncated radix header"))?;
    pivco_ensure!(
        header[..8] == (output.len() as u64).to_le_bytes(),
        "wrong radix output length"
    );
    let radix = match header[8] {
        0 if !output.is_empty() => 256,
        n => usize::from(n),
    };
    let width = header[9];
    pivco_ensure!(
        radix <= output.len() && (1..=max_width(radix)).contains(&width),
        "invalid radix dimensions"
    );
    let (alphabet, payload) = rest
        .split_at_checked(radix)
        .ok_or_else(|| pivco_err!("truncated radix alphabet"))?;
    pivco_ensure!(
        alphabet.windows(2).all(|p| p[0] < p[1]),
        "invalid radix alphabet"
    );

    let mut trees = Vec::new();
    let view = BytesView::parse(payload, &mut trees)?;
    let width = usize::from(width);
    pivco_ensure!(
        view.len() == output.len().div_ceil(width),
        "wrong radix code count"
    );
    for (group, code) in output.chunks_mut(width).zip(view.decode()?) {
        let mut value = usize::from(code);
        for b in group {
            *b = alphabet[value % radix];
            value /= radix;
        }
        // Also rejects nonzero padding when the final group is short.
        pivco_ensure!(value == 0, "radix code outside alphabet");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decompress_bytes;

    #[test]
    fn five_symbols_have_a_fifteen_byte_header() -> Result<()> {
        let input = b"ACGNTACG";
        let encoded = compress(input, None, ByteOptions::pha())?;
        assert_eq!(&encoded[8..15], b"\x05\x03ACGNT");
        assert_eq!(decompress_bytes(&encoded[15..])?, [55, 23, 11]);
        let mut output = [0; 8];
        decompress_into(&encoded, &mut output)?;
        assert_eq!(&output, input);
        Ok(())
    }

    #[test]
    fn every_alphabet_and_width() -> Result<()> {
        for size in 0..=256 {
            let input: Vec<_> = (0..size).rev().map(|n| n as u8).collect();
            for width in 1..=max_width(size) {
                let encoded = compress(&input, Some(width), ByteOptions::ph().with_block_size(7))?;
                let mut output = alloc::vec![0;size];
                decompress_into(&encoded, &mut output)?;
                assert_eq!(output, input);
            }
            assert!(compress(&input, Some(max_width(size) + 1), ByteOptions::ph()).is_err());
        }
        Ok(())
    }

    #[test]
    fn reject_bad_metadata_and_codes() -> Result<()> {
        let mut output = [0; 5];
        let encoded = compress(b"ACGNT", None, ByteOptions::ph())?;
        for n in 0..encoded.len() {
            assert!(decompress_into(&encoded[..n], &mut output).is_err());
        }
        for (i, value) in [(0, 6), (8, 0), (9, 0), (9, 4), (10, b'C'), (11, b'A')] {
            let mut bad = encoded.clone();
            bad[i] = value;
            assert!(decompress_into(&bad, &mut output).is_err());
        }
        for codes in [&[0][..], &[125, 0], &[0, 25]] {
            let mut bad = encoded[..15].to_vec();
            compress_bytes_into(codes, ByteOptions::ph(), &mut bad)?;
            assert!(decompress_into(&bad, &mut output).is_err());
        }
        Ok(())
    }
}
