// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Experimental byte formats, available with the `unstable-formats` Cargo feature.
//!
//! Use this for temporary data with a matching reader and writer. The `PVCX`
//! container is outside [`crate::FormatVersion`]. It can change between releases.
//! Regular Pivco APIs continue to read and write only numbered formats, even
//! when a dependency enables this Cargo feature.
//!
//! ```
//! use pivco::unstable;
//! let data = b"banana bandana".repeat(1024);
//! let bytes = unstable::compress(&data)?;
//! assert_eq!(unstable::decompress(&bytes)?, data);
//! assert!(pivco::decompress(&bytes).is_err());
//! # Ok::<(), pivco::Error>(())
//! ```

use crate::error::{pivco_ensure, pivco_err};
use crate::{
    BYTE_BLOCK_SIZE, ByteBlock, ByteDecoder, ByteEncoder, Error, PivcoTree, PivcoTreeMode, Result,
    histogram,
};
use alloc::vec::Vec;

const MAGIC: &[u8; 4] = b"PVCX";
const SEGMENT_SIZE: usize = BYTE_BLOCK_SIZE * 4;
const RAW: u16 = u16::MAX;
const _: () = assert!(BYTE_BLOCK_SIZE < RAW as usize);

/// Compresses bytes into a temporary experimental container.
pub fn compress(input: &[u8]) -> Result<Vec<u8>> {
    let mut dst = Vec::new();
    dst.extend_from_slice(MAGIC);
    dst.extend_from_slice(&(input.len() as u64).to_le_bytes());
    let mut encoder = ByteEncoder::new();
    let mut headers = Vec::new();
    let mut body = Vec::new();
    for segment in input.chunks(SEGMENT_SIZE) {
        let tree = PivcoTree::from_histogram(&histogram(segment), PivcoTreeMode::Huffman, true);
        let size = u16::try_from(tree.serialized_len())
            .map_err(|_| Error::LimitExceeded("Tree too large".into()))?;
        dst.extend_from_slice(&size.to_le_bytes());
        tree.write_to(&mut dst);
        for block in segment.chunks(BYTE_BLOCK_SIZE) {
            headers.clear();
            body.clear();
            encoder.encode_block(&tree, block, true, &mut headers, &mut body)?;
            if headers.len() + body.len() >= block.len() {
                dst.extend_from_slice(&RAW.to_le_bytes());
                dst.extend_from_slice(block);
            } else {
                dst.extend_from_slice(&(headers.len() as u16).to_le_bytes());
                dst.extend_from_slice(&(body.len() as u16).to_le_bytes());
                dst.extend_from_slice(&headers);
                dst.extend_from_slice(&body);
            }
        }
    }
    Ok(dst)
}

fn take<'a>(src: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    src.split_off(..n)
        .ok_or_else(|| pivco_err!("Truncated experimental Pivco stream"))
}

fn short(src: &mut &[u8]) -> Result<u16> {
    let b = take(src, 2)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

/// Decodes a complete experimental container from this build.
pub fn decompress(mut src: &[u8]) -> Result<Vec<u8>> {
    pivco_ensure!(
        take(&mut src, 4)? == MAGIC,
        "Expected experimental Pivco magic"
    );
    let mut bytes = [0; 8];
    bytes.copy_from_slice(take(&mut src, 8)?);
    let len = usize::try_from(u64::from_le_bytes(bytes))
        .map_err(|_| Error::LimitExceeded("Experimental output too large".into()))?;
    let mut decoder = ByteDecoder::new();
    let mut dst = Vec::new();
    // Never allocate the untrusted length up front. Grow by at most one block
    // after reading its complete framing.
    while dst.len() < len {
        let size = usize::from(short(&mut src)?);
        let tree = PivcoTree::from_bytes(take(&mut src, size)?)?;
        let mut left = (len - dst.len()).min(SEGMENT_SIZE);
        while left != 0 {
            let n = left.min(BYTE_BLOCK_SIZE);
            left -= n;
            let h = short(&mut src)?;
            if h == RAW {
                dst.extend_from_slice(take(&mut src, n)?);
                continue;
            }
            let b = usize::from(short(&mut src)?);
            pivco_ensure!(
                usize::from(h) + b < n && b.is_multiple_of(4),
                "Invalid experimental block lengths"
            );
            let block = ByteBlock {
                headers: take(&mut src, usize::from(h))?,
                body: take(&mut src, b)?,
            };
            let start = dst.len();
            dst.resize(start + n, 0);
            decoder.decode_block(&tree, block, n, &mut dst[start..])?;
        }
    }
    pivco_ensure!(src.is_empty(), "Trailing experimental Pivco data");
    Ok(dst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ByteOptions, FormatVersion, compress_bytes};
    use alloc::vec;

    #[test]
    fn separate_from_numbered_formats() -> Result<()> {
        for input in [
            vec![],
            vec![7],
            vec![8; SEGMENT_SIZE + 1],
            (0..=255).cycle().take(4096).collect(),
            b"banana bandana".repeat(12000),
        ] {
            let stable =
                compress_bytes(&input, ByteOptions::pha().with_version(FormatVersion::V1))?;
            let trial = compress(&input)?;
            assert_eq!(decompress(&trial)?, input);
            assert_eq!(crate::decompress(&stable)?, input);
            assert!(crate::decompress(&trial).is_err());
            assert!(decompress(&stable).is_err());
            assert_eq!(stable[4], FormatVersion::V1.to_byte());
        }
        Ok(())
    }

    #[test]
    fn reject_invalid_framing() -> Result<()> {
        let mut wire = compress(&[2; 256])?;
        for i in 0..wire.len() {
            assert!(decompress(&wire[..i]).is_err());
        }
        wire.push(0);
        assert!(decompress(&wire).is_err());
        wire[4..12].fill(255);
        assert!(decompress(&wire).is_err());
        Ok(())
    }
}
