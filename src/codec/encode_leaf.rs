// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use super::{encode_internal_node, finish_direct_internal_frame, predicted_raw_hdr_len};
use crate::bitmap_rans::write_node_bitmap;
use crate::error::Result;
use crate::simd::PARTITION_SLACK;
use crate::tree::{ChildSpec, PivcoNode, PivcoTree};
use alloc::vec::Vec;

/// Encodes trusted bytes under a root with exactly one non-leaf child. Comparing bytes
/// with the root leaf builds the same bitmap as rank partitioning. Only the compacted
/// child bytes need mapping; the majority leaf never enters the rank buffer.
/// Returns false before writes for other shapes or unsupported SIMD.
#[expect(clippy::too_many_arguments)]
pub(crate) fn encode_block_symbols_one_child(
    tree: &PivcoTree,
    symbols: &[u8],
    ranks_buf: &mut [u8],
    pha_enabled: bool,
    bm_scratch: &mut [u8],
    rans_words: &mut Vec<u16>,
    alt_buf: &mut [u8],
    hdr_buf: &mut Vec<u8>,
    dst: &mut Vec<u8>,
) -> Result<bool> {
    let n = symbols.len();
    if n == 0 {
        return Ok(false);
    }
    let PivcoNode::Internal {
        tree_depth,
        left_child,
        right_child,
        ..
    } = tree.nodes[0]
    else {
        return Ok(false);
    };
    let (child, left, leaf) = match (left_child, right_child) {
        (ChildSpec::Node(c), ChildSpec::Leaf(s)) => (c, true, s),
        (ChildSpec::Leaf(s), ChildSpec::Node(c)) => (c, false, s),
        _ => return Ok(false),
    };
    let Some(k_right) = crate::simd::partition_leaf_child(
        symbols,
        leaf,
        &mut bm_scratch[..n.div_ceil(8)],
        alt_buf,
        left,
    ) else {
        return Ok(false);
    };
    hdr_buf.clear();
    if hdr_buf.capacity() < 256 {
        hdr_buf.reserve(256 - hdr_buf.capacity());
    }
    let start = dst.len();
    let b0_pred = (2 + predicted_raw_hdr_len(tree) + 3) & !3;
    let body_base = start + b0_pred;
    dst.reserve(b0_pred + n + (n >> 2) + 64);
    dst.resize(body_base, 0);
    write_node_bitmap(
        &bm_scratch[..n.div_ceil(8)],
        n,
        k_right,
        usize::from(tree_depth),
        false,
        pha_enabled,
        rans_words,
        hdr_buf,
        dst,
        body_base,
    );
    let child_len = if left { n - k_right } else { k_right };
    if child_len > 0 {
        // The compacted raw bytes are no longer needed after mapping, so the alternate
        // arena can immediately serve the child's ordinary recursive partitioning.
        crate::simd::map_bytes_lut_bounded(
            &alt_buf[..child_len],
            &tree.sym_to_rank,
            tree.max_sym,
            &mut ranks_buf[..child_len],
        );
        encode_internal_node(
            false,
            tree,
            u16::from(child),
            &mut ranks_buf[..child_len + PARTITION_SLACK],
            child_len,
            pha_enabled,
            bm_scratch,
            rans_words,
            alt_buf,
            hdr_buf,
            dst,
            body_base,
        );
    }
    finish_direct_internal_frame(hdr_buf, dst, start, b0_pred)?;
    Ok(true)
}

/// Writes the two binary bitmaps of a trusted three-symbol tree directly from source
/// bytes. The child bitmap is PEXT-packed from the original source positions, so neither
/// a mapped-rank buffer nor a compacted child-byte buffer is needed.
pub(crate) fn encode_block_symbols_spine(
    tree: &PivcoTree,
    symbols: &[u8],
    pha: bool,
    bm: &mut Vec<u8>,
    rans: &mut Vec<u16>,
    hdr: &mut Vec<u8>,
    dst: &mut Vec<u8>,
) -> Result<bool> {
    let PivcoNode::Internal {
        left_child,
        right_child,
        tree_depth: root_depth,
        ..
    } = tree.nodes[0]
    else {
        return Ok(false);
    };
    let (leaf, child, root_right) = match (left_child, right_child) {
        (ChildSpec::Leaf(s), ChildSpec::Node(c)) => (s, c, false),
        (ChildSpec::Node(c), ChildSpec::Leaf(s)) => (s, c, true),
        _ => return Ok(false),
    };
    let PivcoNode::Internal {
        left_child: ChildSpec::Leaf(_),
        right_child: ChildSpec::Leaf(last),
        tree_depth: child_depth,
        ..
    } = tree.nodes[usize::from(child)]
    else {
        return Ok(false);
    };
    if !crate::simd::encode_spine_available() {
        return Ok(false);
    }
    let stride = symbols.len().div_ceil(8);
    bm.resize(bm.len().max(2 * stride), 0);
    let (child_len, child_ones) =
        crate::simd::encode_spine_bits(symbols, [leaf, last], root_right, bm);
    let root_ones = if root_right {
        symbols.len() - child_len
    } else {
        child_len
    };
    hdr.clear();
    if hdr.capacity() < 256 {
        hdr.reserve(256 - hdr.capacity());
    }
    let start = dst.len();
    let b0 = (2 + predicted_raw_hdr_len(tree) + 3) & !3;
    let base = start + b0;
    dst.reserve(b0 + symbols.len() + (symbols.len() >> 2) + 64);
    dst.resize(base, 0);
    write_node_bitmap(
        &bm[..stride],
        symbols.len(),
        root_ones,
        usize::from(root_depth),
        false,
        pha,
        rans,
        hdr,
        dst,
        base,
    );
    if child_len != 0 {
        write_node_bitmap(
            &bm[stride..stride + child_len.div_ceil(8)],
            child_len,
            child_ones,
            usize::from(child_depth),
            true,
            pha,
            rans,
            hdr,
            dst,
            base,
        );
    }
    finish_direct_internal_frame(hdr, dst, start, b0)?;
    Ok(true)
}
