// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use alloc::vec::Vec;

use super::pad_body;
use crate::bitmap_rans::write_split_node_bitmap;
use crate::error::Result;
use crate::tree::ChildSpec;
use crate::tree::PivcoNode;
use crate::tree::PivcoTree;

/// Writes the two binary bitmaps of a trusted three-symbol tree directly from source
/// bytes. The child bitmap is bit-extracted from the original source positions, so neither
/// a mapped-rank buffer nor a compacted child-byte buffer is needed.
#[inline(never)]
#[expect(clippy::too_many_arguments)]
pub(crate) fn encode_block_symbols_spine(
    lvl: crate::simd::Level,
    tree: &PivcoTree,
    symbols: &[u8],
    pha_enabled: bool,
    bm_scratch: &mut Vec<u8>,
    rans_words: &mut Vec<u16>,
    headers: &mut Vec<u8>,
    body: &mut Vec<u8>,
) -> Result<bool> {
    let n = symbols.len();
    if n == 0 || !crate::simd::encode_spine_available(lvl) {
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
    let stride = n.div_ceil(8);
    if bm_scratch.len() < 2 * stride {
        bm_scratch.resize(2 * stride, 0);
    }
    let Some((child_len, child_ones)) =
        crate::simd::encode_spine_bits(lvl, symbols, [leaf, last], root_right, bm_scratch)
    else {
        return Ok(false);
    };
    let root_ones = if root_right { n - child_len } else { child_len };
    let start = body.len();
    write_split_node_bitmap(
        lvl,
        &bm_scratch[..stride],
        n,
        root_ones,
        usize::from(root_depth),
        false,
        pha_enabled,
        rans_words,
        headers,
        body,
        start,
    )?;
    if child_len != 0 {
        write_split_node_bitmap(
            lvl,
            &bm_scratch[stride..stride + child_len.div_ceil(8)],
            child_len,
            child_ones,
            usize::from(child_depth),
            true,
            pha_enabled,
            rans_words,
            headers,
            body,
            start,
        )?;
    }
    pad_body(body, start);
    Ok(true)
}
