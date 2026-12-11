// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use alloc::vec::Vec;

use super::encode_internal_node;
use super::finish_buffered_frame;
use super::finish_direct_ph_frame;
use crate::bitmap_rans::write_split_node_bitmap;
use crate::error::Result;
use crate::simd::PARTITION_SLACK;
use crate::tree::ChildSpec;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;

/// Encodes trusted bytes under a root with exactly one non-leaf child. Comparing bytes
/// with the root leaf builds the same bitmap as rank partitioning. Only the compacted
/// child bytes need mapping; the majority leaf never enters the rank buffer.
/// Returns `Ok(false)` before writes for other shapes or unsupported SIMD.
#[expect(clippy::too_many_arguments)]
pub(crate) fn encode_block_symbols_one_child(
    tree: &PivcoTree,
    symbols: &[u8],
    ranks_buf: &mut [u8],
    pha_enabled: bool,
    bm_scratch: &mut [u8],
    arena: &mut [Vec<u8>],
    rans_words: &mut Vec<u16>,
    hdr_buf: &mut Vec<u8>,
    body_buf: &mut Vec<u8>,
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
    if !crate::simd::partition_leaf_child_available() {
        return Ok(false);
    }
    let Some((level0, rest_arena)) = arena.split_first_mut() else {
        return Ok(false);
    };
    let stride = n + PARTITION_SLACK;
    if level0.len() < stride {
        level0.resize(stride, 0);
    }
    let nbytes = n.div_ceil(8);
    let Some(k_right) =
        crate::simd::partition_leaf_child(symbols, leaf, &mut bm_scratch[..nbytes], level0, left)
    else {
        return Ok(false);
    };
    let child_len = if left { n - k_right } else { k_right };
    if child_len > 0 {
        crate::simd::map_bytes_lut_bounded(
            &level0[..child_len],
            &tree.sym_to_rank,
            tree.max_sym,
            &mut ranks_buf[..child_len],
        );
    }
    if pha_enabled {
        hdr_buf.clear();
        body_buf.clear();
        write_split_node_bitmap(
            &bm_scratch[..nbytes],
            n,
            k_right,
            usize::from(tree_depth),
            false,
            true,
            rans_words,
            hdr_buf,
            body_buf,
        )?;
        if child_len > 0 {
            encode_internal_node(
                tree,
                child,
                &ranks_buf[..child_len],
                None,
                true,
                bm_scratch,
                rest_arena,
                rans_words,
                hdr_buf,
                body_buf,
            )?;
        }
        finish_buffered_frame(hdr_buf, body_buf, dst)?;
    } else {
        let max_hdr_len = usize::from(tree.ph_max_hdr_len);
        let b0_max = (2 + max_hdr_len + 3) & !3;
        let block_start = dst.len();
        dst.resize(block_start + b0_max, 0);
        hdr_buf.clear();
        write_split_node_bitmap(
            &bm_scratch[..nbytes],
            n,
            k_right,
            usize::from(tree_depth),
            false,
            false,
            rans_words,
            hdr_buf,
            dst,
        )?;
        if child_len > 0 {
            encode_internal_node(
                tree,
                child,
                &ranks_buf[..child_len],
                None,
                false,
                bm_scratch,
                rest_arena,
                rans_words,
                hdr_buf,
                dst,
            )?;
        }
        finish_direct_ph_frame(hdr_buf, dst, block_start, b0_max)?;
    }
    Ok(true)
}

/// Writes the two binary bitmaps of a trusted three-symbol tree directly from source
/// bytes. The child bitmap is PEXT-packed from the original source positions, so neither
/// a mapped-rank buffer nor a compacted child-byte buffer is needed.
#[expect(clippy::too_many_arguments)]
pub(crate) fn encode_block_symbols_spine(
    tree: &PivcoTree,
    symbols: &[u8],
    pha_enabled: bool,
    bm_scratch: &mut Vec<u8>,
    rans_words: &mut Vec<u16>,
    hdr_buf: &mut Vec<u8>,
    body_buf: &mut Vec<u8>,
    dst: &mut Vec<u8>,
) -> Result<bool> {
    let n = symbols.len();
    if n == 0 {
        return Ok(false);
    }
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
    let stride = n.div_ceil(8);
    if bm_scratch.len() < 2 * stride {
        bm_scratch.resize(2 * stride, 0);
    }
    let (child_len, child_ones) =
        crate::simd::encode_spine_bits(symbols, [leaf, last], root_right, bm_scratch);
    let root_ones = if root_right { n - child_len } else { child_len };
    if pha_enabled {
        hdr_buf.clear();
        body_buf.clear();
        write_split_node_bitmap(
            &bm_scratch[..stride],
            n,
            root_ones,
            usize::from(root_depth),
            false,
            true,
            rans_words,
            hdr_buf,
            body_buf,
        )?;
        if child_len != 0 {
            write_split_node_bitmap(
                &bm_scratch[stride..stride + child_len.div_ceil(8)],
                child_len,
                child_ones,
                usize::from(child_depth),
                true,
                true,
                rans_words,
                hdr_buf,
                body_buf,
            )?;
        }
        finish_buffered_frame(hdr_buf, body_buf, dst)?;
    } else {
        let max_hdr_len = usize::from(tree.ph_max_hdr_len);
        let b0_max = (2 + max_hdr_len + 3) & !3;
        let block_start = dst.len();
        dst.resize(block_start + b0_max, 0);
        hdr_buf.clear();
        write_split_node_bitmap(
            &bm_scratch[..stride],
            n,
            root_ones,
            usize::from(root_depth),
            false,
            false,
            rans_words,
            hdr_buf,
            dst,
        )?;
        if child_len != 0 {
            write_split_node_bitmap(
                &bm_scratch[stride..stride + child_len.div_ceil(8)],
                child_len,
                child_ones,
                usize::from(child_depth),
                true,
                false,
                rans_words,
                hdr_buf,
                dst,
            )?;
        }
        finish_direct_ph_frame(hdr_buf, dst, block_start, b0_max)?;
    }
    Ok(true)
}
