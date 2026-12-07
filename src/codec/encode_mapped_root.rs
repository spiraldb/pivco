// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

/// Keeps every potentially selected `RawQuad` root on the existing writer path.
fn may_rawquad(tree: &PivcoTree, left: u16, right: u16) -> bool {
    let (
        PivcoNode::Internal {
            left_child: c0,
            right_child: c1,
            ..
        },
        PivcoNode::Internal {
            left_child: c2,
            right_child: c3,
            ..
        },
    ) = (
        tree.nodes[usize::from(left)],
        tree.nodes[usize::from(right)],
    )
    else {
        return false;
    };
    let mut mask = 0u8;
    for (i, c) in [c0, c1, c2, c3].iter().enumerate() {
        if matches!(c, ChildSpec::Node(_)) {
            mask |= 1 << i;
        }
    }
    mask.count_ones() <= 2 && mask & 0b0011 != 0b0011 && mask & 0b1100 != 0b1100
}

#[expect(clippy::too_many_arguments)]
pub(crate) fn encode_block_symbols_two_children(
    tree: &PivcoTree,
    symbols: &[u8],
    ranks_buf: &mut [u8],
    pha: bool,
    bm: &mut [u8],
    rans: &mut Vec<u16>,
    alt: &mut [u8],
    hdr: &mut Vec<u8>,
    dst: &mut Vec<u8>,
) -> Result<bool> {
    let n = symbols.len();
    if n < 128 || !crate::simd::mapped_root_available() {
        return Ok(false);
    }
    let PivcoNode::Internal {
        pivot_rank,
        left_child: ChildSpec::Node(left),
        right_child: ChildSpec::Node(right),
        ..
    } = tree.nodes[0]
    else {
        return Ok(false);
    };
    if may_rawquad(tree, left.into(), right.into()) {
        return Ok(false);
    }
    debug_assert!(ranks_buf.len() >= n + PARTITION_SLACK && alt.len() >= n + PARTITION_SLACK);
    hdr.clear();
    if hdr.capacity() < 256 {
        hdr.reserve(256 - hdr.capacity());
    }
    let start = dst.len();
    let predicted = (2 + predicted_raw_hdr_len(tree) + 3) & !3;
    let body_base = start + predicted;
    dst.reserve(predicted + n + (n >> 2) + 64);
    dst.resize(body_base, 0);
    let Some(k_right) = crate::simd::partition_mapped_root(
        symbols,
        &tree.sym_to_rank,
        tree.max_sym,
        pivot_rank,
        &mut bm[..n.div_ceil(8)],
        ranks_buf,
        alt,
    ) else {
        dst.truncate(start);
        return Ok(false);
    };
    finish_partitioned_node(
        false, tree, 0, ranks_buf, n, k_right, pha, bm, rans, alt, hdr, dst, body_base,
    );
    finish_direct_internal_frame(hdr, dst, start, predicted)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn cases() -> Vec<(PivcoTree, Vec<u8>, usize)> {
        let mut cases = Vec::new();
        for size in [4usize, 5, 8, 17, 31, 64, 127, 128, 255, 256] {
            let alphabet: Vec<u8> = (0..size)
                .map(|r| {
                    if size <= 128 {
                        (2 * r) as u8
                    } else if size < 256 && r >= 127 {
                        (r + 1) as u8
                    } else {
                        r as u8
                    }
                })
                .collect();
            for pattern in 0..3 {
                let mut counts = [0u64; 256];
                for (i, &symbol) in alphabet.iter().enumerate() {
                    let weight = match pattern {
                        0 => 1,
                        1 => {
                            if i == 0 {
                                1000
                            } else {
                                1
                            }
                        }
                        _ => (i * 73 % size) + 1,
                    };
                    // Force the existing OP constructor's u64 path under MSAN.
                    counts[usize::from(symbol)] = (weight as u64) << 32;
                }
                for mode in [
                    crate::PivcoTreeMode::Huffman,
                    crate::PivcoTreeMode::OrderPreserving,
                ] {
                    for flat in [false, true] {
                        let tree = PivcoTree::from_histogram(&counts, mode, flat);
                        cases.push((tree, alphabet.clone(), pattern));
                    }
                }
            }
        }
        cases
    }

    fn one_case(
        tree: &PivcoTree,
        alphabet: &[u8],
        pattern: usize,
        n: usize,
        offset: usize,
        pha: bool,
    ) -> Result<bool> {
        let mut source = vec![0xA7u8; offset + n];
        for (i, byte) in source[offset..].iter_mut().enumerate() {
            let idx = if pattern == 1 || pattern == 2 && i % 17 != 0 {
                0
            } else {
                (i * 73 + i / 11) % alphabet.len()
            };
            *byte = alphabet[idx];
        }
        let original = source.clone();
        let stride = n + PARTITION_SLACK;
        let alt_len = if tree.max_internal_depth > 1 {
            2 * stride
        } else {
            stride
        };
        let bm_len = 2 * n.div_ceil(8);
        let mut ranks = vec![0xA7u8; offset + stride + 17];
        let mut alt = vec![0xA7u8; offset + alt_len + 17];
        let mut bitmap = vec![0xA7u8; offset + bm_len + 17];
        let mut words = Vec::new();
        let mut headers = Vec::new();
        let mut actual = vec![0xA7u8; offset];
        let used = encode_block_symbols_two_children(
            tree,
            &source[offset..],
            &mut ranks[offset..offset + stride],
            pha,
            &mut bitmap[offset..offset + bm_len],
            &mut words,
            &mut alt[offset..offset + alt_len],
            &mut headers,
            &mut actual,
        )?;
        if used {
            let mut expected = vec![0xA7u8; offset];
            crate::ByteEncoder::new().encode_block(tree, &source[offset..], pha, &mut expected)?;
            assert_eq!(
                actual, expected,
                "n={n} offset={offset} pha={pha} pattern={pattern}"
            );
            let mut decoded = vec![0u8; n];
            crate::ByteDecoder::new().decode_block(tree, &actual[offset..], n, &mut decoded)?;
            assert_eq!(decoded, source[offset..]);
        } else {
            assert_eq!(actual, vec![0xA7u8; offset]);
        }
        assert_eq!(source, original);
        for (buffer, len) in [(&ranks, stride), (&alt, alt_len), (&bitmap, bm_len)] {
            assert!(
                buffer[..offset]
                    .iter()
                    .chain(&buffer[offset + len..])
                    .all(|&b| b == 0xA7)
            );
        }
        Ok(used)
    }

    fn run() -> Result<()> {
        let available = crate::simd::mapped_root_available();
        let mut accepted = 0;
        let mut rawquad_skips = 0;
        for (tree, alphabet, pattern) in cases() {
            let rawquad = match tree.nodes[0] {
                PivcoNode::Internal {
                    left_child: ChildSpec::Node(l),
                    right_child: ChildSpec::Node(r),
                    ..
                } => may_rawquad(&tree, u16::from(l), u16::from(r)),
                _ => false,
            };
            for n in [127usize, 128, 129, 511, 512, 8191, 32_768] {
                for offset in [1usize, 63] {
                    for pha in [false, true] {
                        let used = one_case(&tree, &alphabet, pattern, n, offset, pha)?;
                        if rawquad || n < 128 || !available {
                            assert!(!used);
                        }
                        accepted += usize::from(used);
                        rawquad_skips += usize::from(rawquad && n >= 128 && !used);
                    }
                }
            }
        }
        if available {
            assert!(accepted > 0 && rawquad_skips > 0);
        }
        Ok(())
    }

    #[test]
    fn mapped_binary_root_matches_checked_wire_and_bounds() -> Result<()> {
        run()?;
        #[cfg(all(target_arch = "x86_64", feature = "std"))]
        for cap in [crate::simd::KernelCap::V4, crate::simd::KernelCap::NoAvx512] {
            crate::simd::set_kernel_cap(cap);
            let result = run();
            crate::simd::set_kernel_cap(crate::simd::KernelCap::Native);
            result?;
        }
        Ok(())
    }
}
