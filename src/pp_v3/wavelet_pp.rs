// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! PIVCO++ v3 wavelet-tree codec with maximal `Flat(D = 2..=6)` subtree
//! collapsing, 1-level `ctx1` Order-1 root splitting across 8 independent lanes,
//! Dual Plain/Gray-Tile RRR-15 node bitmaps, and `Pow2-Bin` `u32` encoding.

use alloc::collections::BinaryHeap;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::{Ordering, Reverse};

use crate::Result;
use crate::error::pivco_err;

use super::pack::{
    decode_flat_at, histogram_u8_4way, merge_cst_cst, merge_cst_side, merge_vec_vec,
    pack_flat_codes, popcount_bits, split_syms, unpack_flat, widen_u8_to_u32,
};
use super::rrr::{
    BitWriter64, MAX_RRR_TILES, StreamTag, decode_bitmap_rrr15_fast, encode_stream_dual_v3,
    rrr15_bit_and_rank1_fast, rrr15_rank1_fast, validate_rrr15_checked,
};

/// Block size (values per independently-decoded block) for PIVCO++ v3.
pub const BLOCK_LEN: usize = 8_192;
/// Number of independent Order-1 context lanes per full block.
pub const O1_LANES: usize = 8;
/// Values per Order-1 context lane (`BLOCK_LEN / O1_LANES`).
pub const O1_LANE_LEN: usize = BLOCK_LEN / O1_LANES;
/// Wire identifier for the Dual Plain/Gray-Tile RRR-15 bitmap codec.
pub const RRR_VARIANT_ID_DUAL15: u8 = 1;
/// Maximum decoded element count accepted by [`PivcoPpBytes::from_bytes`] and
/// [`PivcoPpU32::from_bytes`] (64 Mi elements), preventing 12-byte single-leaf
/// wire buffers from triggering multi-gigabyte allocations on [`PivcoPpBytes::decode`]
/// or [`PivcoPpU32::decode`].
pub const MAX_STREAM_LEN: usize = 64 * 1024 * 1024;

const MAX_WORDS_PER_BLK: usize = BLOCK_LEN / 64 + 1;
const MERGE_SLACK: usize = 64;

const MAGIC_BYTES: &[u8; 4] = b"PV3B";
const MAGIC_INTS: &[u8; 4] = b"PV3I";
const WIRE_VERSION: u8 = 3;

static ZERO_WORDS: [u64; MAX_WORDS_PER_BLK] = [0u64; MAX_WORDS_PER_BLK];
static ONES_WORDS: [u64; MAX_WORDS_PER_BLK] = [u64::MAX; MAX_WORDS_PER_BLK];

/// Encoder configuration for PIVCO++ v3.
///
/// All options are self-describing on the wire: any buffer produced by any
/// [`PivcoPpConfig`] can be decoded by [`PivcoPpBytes::from_bytes`] and
/// [`PivcoPpU32::from_bytes`] without passing the config back in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PivcoPpConfig {
    /// Enable adaptive 1-level `ctx1` Order-1 root splitting when it beats Order-0.
    pub enable_order1: bool,
    /// Require a small (~1.5%) compression-ratio margin before picking RRR-15 over Raw
    /// on Order-0 bitmaps, trading negligible size for higher decode throughput.
    pub use_hysteresis: bool,
}

impl Default for PivcoPpConfig {
    #[inline]
    fn default() -> Self {
        Self {
            enable_order1: true,
            use_hysteresis: true,
        }
    }
}

impl PivcoPpConfig {
    /// Returns the default configuration (Order-1 enabled, RRR hysteresis enabled).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enable_order1: true,
            use_hysteresis: true,
        }
    }

    /// Returns a configuration that disables Order-1 root splitting (Order-0 only).
    #[inline]
    #[must_use]
    pub const fn order0_only() -> Self {
        Self {
            enable_order1: false,
            use_hysteresis: true,
        }
    }
}

#[inline]
fn pow2_encode_u32(v: u32) -> (u8, u32, u32) {
    if v < 16 {
        (v as u8, 0, 0)
    } else {
        let msb = v.ilog2();
        let ebits = msb - 2;
        let sub = (v >> ebits) & 3;
        let sym = (16 + (msb - 4) * 4 + sub) as u8;
        let extra = v & ((1u32 << ebits) - 1);
        (sym, extra, ebits)
    }
}

#[derive(Clone, Copy)]
struct Pow2Info {
    base: u32,
    ebits: u8,
    mask: u32,
}

static POW2_LUT: [Pow2Info; 256] = {
    let mut tab = [Pow2Info {
        base: 0,
        ebits: 0,
        mask: 0,
    }; 256];
    let mut s = 0usize;
    while s < 256 {
        if s < 16 {
            tab[s] = Pow2Info {
                base: s as u32,
                ebits: 0,
                mask: 0,
            };
        } else {
            let idx = (s - 16) as u32;
            let msb = 4 + (idx >> 2);
            let sub = idx & 3;
            let ebits = msb - 2;
            if ebits <= 29 {
                let base = (4 + sub) << ebits;
                let mask = (1u32 << ebits) - 1;
                tab[s] = Pow2Info {
                    base,
                    ebits: ebits as u8,
                    mask,
                };
            }
        }
        s += 1;
    }
    tab
};

#[derive(Clone, Copy, Debug)]
enum WtNodeFast {
    Leaf(u8),
    Flat { depth: u8, c2s: [u8; 64] },
    Internal { left: u16, right: u16 },
}

#[derive(Clone)]
struct WtTreeV3 {
    nodes: Vec<WtNodeFast>,
    root: u16,
    uniform_ebits: Vec<Option<u8>>,
    sym_code: [u16; 256],
    sym_code_aligned: [u16; 256],
    active_syms: Vec<(u8, u8)>,
}

#[derive(Clone, Copy)]
enum RawNode {
    Leaf(u8),
    Internal { left: u16, right: u16 },
}

fn check_uniform_depth(raw: &[RawNode], idx: u16) -> Option<u8> {
    match raw[usize::from(idx)] {
        RawNode::Leaf(_) => Some(0),
        RawNode::Internal { left, right } => {
            let dl = check_uniform_depth(raw, left)?;
            let dr = check_uniform_depth(raw, right)?;
            (dl == dr).then_some(dl + 1)
        }
    }
}

fn collect_flat_c2s(raw: &[RawNode], idx: u16, code: usize, c2s: &mut [u8; 64]) {
    match raw[usize::from(idx)] {
        RawNode::Leaf(sym) => c2s[code] = sym,
        RawNode::Internal { left, right } => {
            collect_flat_c2s(raw, left, code << 1, c2s);
            collect_flat_c2s(raw, right, (code << 1) | 1, c2s);
        }
    }
}

fn build_collapsed(
    raw: &[RawNode],
    idx: u16,
    tree_depth: u8,
    min_flat_depth: u8,
    out: &mut Vec<WtNodeFast>,
) -> u16 {
    match raw[usize::from(idx)] {
        RawNode::Leaf(sym) => {
            let id = out.len() as u16;
            out.push(WtNodeFast::Leaf(sym));
            id
        }
        RawNode::Internal { left, right } => {
            if tree_depth >= min_flat_depth
                && let Some(depth) = check_uniform_depth(raw, idx)
                && (2..=6).contains(&depth)
            {
                let mut c2s = [0u8; 64];
                collect_flat_c2s(raw, idx, 0, &mut c2s);
                let id = out.len() as u16;
                out.push(WtNodeFast::Flat { depth, c2s });
                return id;
            }
            let id = out.len() as u16;
            out.push(WtNodeFast::Internal { left: 0, right: 0 });
            let nl = build_collapsed(raw, left, tree_depth + 1, min_flat_depth, out);
            let nr = build_collapsed(raw, right, tree_depth + 1, min_flat_depth, out);
            out[usize::from(id)] = WtNodeFast::Internal {
                left: nl,
                right: nr,
            };
            id
        }
    }
}

fn compute_uniform_eb(nodes: &[WtNodeFast], idx: u16, out: &mut [Option<u8>]) -> Option<u8> {
    let res = match nodes[usize::from(idx)] {
        WtNodeFast::Leaf(sym) => Some(POW2_LUT[usize::from(sym)].ebits),
        WtNodeFast::Flat { depth, c2s } => {
            let cnt = 1usize << depth;
            let first = POW2_LUT[usize::from(c2s[0])].ebits;
            let same = c2s[1..cnt]
                .iter()
                .all(|&s| POW2_LUT[usize::from(s)].ebits == first);
            same.then_some(first)
        }
        WtNodeFast::Internal { left, right } => {
            let ul = compute_uniform_eb(nodes, left, out);
            let ur = compute_uniform_eb(nodes, right, out);
            match (ul, ur) {
                (Some(a), Some(b)) if a == b => Some(a),
                _ => None,
            }
        }
    };
    out[usize::from(idx)] = res;
    res
}

impl WtTreeV3 {
    fn from_canon(canon: &[(u8, u8)]) -> Result<Self> {
        if canon.is_empty() {
            return Ok(Self::single_leaf(0));
        }
        if canon.len() == 1 {
            return Ok(Self::single_leaf(canon[0].1));
        }
        let mut seen = [false; 256];
        let mut kraft = 0u64;
        for &(len, sym) in canon {
            if len == 0 || len > 12 {
                return Err(pivco_err!("invalid Huffman code length: {len}"));
            }
            if seen[usize::from(sym)] {
                return Err(pivco_err!("duplicate symbol {sym} in Huffman tree"));
            }
            seen[usize::from(sym)] = true;
            kraft += 1u64 << (12 - len);
        }
        if kraft != (1u64 << 12) {
            return Err(pivco_err!("invalid Huffman Kraft sum"));
        }

        let mut sorted: Vec<(u8, u8)> = canon.to_vec();
        sorted.sort_unstable();

        let mut sym_code = [0u16; 256];
        let mut sym_code_aligned = [0u16; 256];
        let mut code = 0u32;
        let mut prev_len = 0u8;
        for &(len, sym) in &sorted {
            if prev_len > 0 {
                code = (code + 1) << (len - prev_len);
            }
            if code >= (1u32 << len) {
                return Err(pivco_err!("canonical Huffman code overflow"));
            }
            sym_code[usize::from(sym)] = code as u16;
            sym_code_aligned[usize::from(sym)] = (code as u16) << (16 - len);
            prev_len = len;
        }

        let mut raw_nodes = vec![RawNode::Internal {
            left: u16::MAX,
            right: u16::MAX,
        }];
        for &(len, sym) in &sorted {
            let c = sym_code[usize::from(sym)];
            let mut cur = 0usize;
            for depth in 0..len {
                let bit = (c >> (len - 1 - depth)) & 1;
                let is_last = depth + 1 == len;
                let next_idx = if is_last {
                    let idx = raw_nodes.len() as u16;
                    raw_nodes.push(RawNode::Leaf(sym));
                    idx
                } else {
                    let existing = match raw_nodes[cur] {
                        RawNode::Internal { left, right } => {
                            if bit == 0 {
                                left
                            } else {
                                right
                            }
                        }
                        RawNode::Leaf(_) => {
                            return Err(pivco_err!("prefix collision in Huffman tree"));
                        }
                    };
                    if existing == u16::MAX {
                        let idx = raw_nodes.len() as u16;
                        raw_nodes.push(RawNode::Internal {
                            left: u16::MAX,
                            right: u16::MAX,
                        });
                        idx
                    } else {
                        existing
                    }
                };
                match &mut raw_nodes[cur] {
                    RawNode::Internal { left, right } => {
                        if bit == 0 {
                            *left = next_idx;
                        } else {
                            *right = next_idx;
                        }
                    }
                    RawNode::Leaf(_) => {
                        return Err(pivco_err!("prefix collision in Huffman tree"));
                    }
                }
                cur = usize::from(next_idx);
            }
        }
        for node in &raw_nodes {
            if let RawNode::Internal { left, right } = *node
                && (left == u16::MAX || right == u16::MAX)
            {
                return Err(pivco_err!("incomplete Huffman tree"));
            }
        }

        let mut nodes = Vec::with_capacity(raw_nodes.len());
        let root = build_collapsed(&raw_nodes, 0, 0, 2, &mut nodes);
        let mut uniform_ebits = vec![None; nodes.len()];
        compute_uniform_eb(&nodes, root, &mut uniform_ebits);

        let active_syms = sorted.iter().map(|&(len, sym)| (sym, len)).collect();
        Ok(Self {
            nodes,
            root,
            uniform_ebits,
            sym_code,
            sym_code_aligned,
            active_syms,
        })
    }

    fn from_hist(hist: &[u64; 256]) -> Self {
        #[derive(Eq, PartialEq)]
        struct HNode {
            freq: u64,
            id: usize,
        }
        impl Ord for HNode {
            fn cmp(&self, other: &Self) -> Ordering {
                self.freq
                    .cmp(&other.freq)
                    .then_with(|| self.id.cmp(&other.id))
            }
        }
        impl PartialOrd for HNode {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        const MAX_LEN: u8 = 12;

        let mut active: Vec<(u64, u8)> = Vec::new();
        for s in 0..256 {
            if hist[s] > 0 {
                active.push((hist[s], s as u8));
            }
        }
        if active.is_empty() {
            return Self::single_leaf(0);
        }
        if active.len() == 1 {
            return Self::single_leaf(active[0].1);
        }

        let n_act = active.len();
        let mut children: Vec<(usize, usize)> = Vec::with_capacity(n_act * 2);
        let mut leaf_sym: Vec<Option<u8>> = Vec::with_capacity(n_act * 2);
        let mut heap = BinaryHeap::new();
        for &(freq, sym) in &active {
            let id = children.len();
            children.push((0, 0));
            leaf_sym.push(Some(sym));
            heap.push(Reverse(HNode { freq, id }));
        }
        while heap.len() > 1 {
            let (Some(Reverse(a)), Some(Reverse(b))) = (heap.pop(), heap.pop()) else {
                break;
            };
            let id = children.len();
            children.push((a.id, b.id));
            leaf_sym.push(None);
            heap.push(Reverse(HNode {
                freq: a.freq + b.freq,
                id,
            }));
        }
        let hroot = heap.pop().map_or(0, |Reverse(node)| node.id);
        let mut sym_len = [0u8; 256];
        let mut stack = vec![(hroot, 0u8)];
        while let Some((id, d)) = stack.pop() {
            if let Some(sym) = leaf_sym[id] {
                sym_len[usize::from(sym)] = d.max(1);
            } else {
                let (l, r) = children[id];
                stack.push((l, d + 1));
                stack.push((r, d + 1));
            }
        }

        let mut syms: Vec<u8> = active.iter().map(|&(_, s)| s).collect();
        syms.sort_by(|&a, &b| {
            hist[usize::from(b)]
                .cmp(&hist[usize::from(a)])
                .then_with(|| a.cmp(&b))
        });
        let mut any_over = false;
        for &s in &syms {
            if sym_len[usize::from(s)] > MAX_LEN {
                sym_len[usize::from(s)] = MAX_LEN;
                any_over = true;
            }
        }
        if any_over {
            let target: u64 = 1u64 << MAX_LEN;
            let mut kraft: u64 = syms
                .iter()
                .map(|&s| 1u64 << (MAX_LEN - sym_len[usize::from(s)]))
                .sum();
            while kraft > target {
                for &s in syms.iter().rev() {
                    let l = sym_len[usize::from(s)];
                    if l < MAX_LEN {
                        kraft -= 1u64 << (MAX_LEN - l - 1);
                        sym_len[usize::from(s)] = l + 1;
                        if kraft <= target {
                            break;
                        }
                    }
                }
            }
            while kraft < target {
                let mut changed = false;
                for &s in &syms {
                    let l = sym_len[usize::from(s)];
                    if l > 1 {
                        let add = 1u64 << (MAX_LEN - l);
                        if kraft + add <= target {
                            kraft += add;
                            sym_len[usize::from(s)] = l - 1;
                            changed = true;
                            if kraft == target {
                                break;
                            }
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }

        let canon: Vec<(u8, u8)> = syms.iter().map(|&s| (sym_len[usize::from(s)], s)).collect();
        match Self::from_canon(&canon) {
            Ok(tree) => tree,
            Err(_) => Self::single_leaf(active[0].1),
        }
    }

    fn single_leaf(sym: u8) -> Self {
        let eb = POW2_LUT[usize::from(sym)].ebits;
        Self {
            nodes: vec![WtNodeFast::Leaf(sym)],
            root: 0,
            uniform_ebits: vec![Some(eb)],
            sym_code: [0; 256],
            sym_code_aligned: [0; 256],
            active_syms: vec![(sym, 0)],
        }
    }

    fn write_to(&self, out: &mut Vec<u8>) {
        let n_act = self.active_syms.len();
        debug_assert!((1..=256).contains(&n_act));
        out.push((n_act - 1) as u8);
        if n_act == 1 {
            out.push(self.active_syms[0].0);
        } else {
            for &(sym, len) in &self.active_syms {
                out.push(sym);
                out.push(len);
            }
        }
    }

    fn read_from(buf: &[u8], pos: &mut usize) -> Result<Self> {
        if *pos >= buf.len() {
            return Err(pivco_err!("truncated tree header"));
        }
        let n_act = usize::from(buf[*pos]) + 1;
        *pos += 1;
        if n_act == 1 {
            if *pos >= buf.len() {
                return Err(pivco_err!("truncated single-leaf tree"));
            }
            let sym = buf[*pos];
            *pos += 1;
            return Ok(Self::single_leaf(sym));
        }
        let need = n_act * 2;
        if pos.checked_add(need).is_none_or(|end| end > buf.len()) {
            return Err(pivco_err!("truncated Huffman symbol table"));
        }
        let mut canon = Vec::with_capacity(n_act);
        for _ in 0..n_act {
            let sym = buf[*pos];
            let len = buf[*pos + 1];
            *pos += 2;
            canon.push((len, sym));
        }
        Self::from_canon(&canon)
    }
}

#[inline]
fn write_count(out: &mut Vec<u8>, n_parent: usize, count: usize) {
    if n_parent <= 255 {
        out.push(count as u8);
    } else {
        out.extend_from_slice(&(count as u16).to_le_bytes());
    }
}

#[inline]
fn read_count(src: &[u8], pos: &mut usize, n_parent: usize) -> usize {
    if n_parent <= 255 {
        let val = usize::from(src[*pos]);
        *pos += 1;
        val
    } else {
        let val = usize::from(u16::from_le_bytes([src[*pos], src[*pos + 1]]));
        *pos += 2;
        val
    }
}

#[inline]
fn read_count_checked(src: &[u8], pos: &mut usize, n_parent: usize) -> Result<usize> {
    if n_parent <= 255 {
        if *pos >= src.len() {
            return Err(pivco_err!("truncated u8 count"));
        }
        let val = usize::from(src[*pos]);
        *pos += 1;
        Ok(val)
    } else {
        if pos.checked_add(2).is_none_or(|end| end > src.len()) {
            return Err(pivco_err!("truncated u16 count"));
        }
        let val = usize::from(u16::from_le_bytes([src[*pos], src[*pos + 1]]));
        *pos += 2;
        Ok(val)
    }
}

#[inline]
fn read_u32_checked(buf: &[u8], pos: &mut usize) -> Result<u32> {
    if pos.checked_add(4).is_none_or(|end| end > buf.len()) {
        return Err(pivco_err!("truncated u32"));
    }
    let val = u32::from_le_bytes([buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]]);
    *pos += 4;
    Ok(val)
}

#[inline]
fn read_u16_checked(buf: &[u8], pos: &mut usize) -> Result<u16> {
    if pos.checked_add(2).is_none_or(|end| end > buf.len()) {
        return Err(pivco_err!("truncated u16"));
    }
    let val = u16::from_le_bytes([buf[*pos], buf[*pos + 1]]);
    *pos += 2;
    Ok(val)
}

/// Reusable scratch buffers for encoding PIVCO++ v3 streams without per-call allocations.
pub struct PpEncodeWorkspace {
    left_bufs: Vec<Vec<u8>>,
    right_bufs: Vec<Vec<u8>>,
    bm_words: [u64; MAX_WORDS_PER_BLK],
    s0_words: [u64; MAX_WORDS_PER_BLK],
    s1_words: [u64; MAX_WORDS_PER_BLK],
    tmp_o0: Vec<u8>,
    tmp_o1: Vec<u8>,
}

impl Default for PpEncodeWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl PpEncodeWorkspace {
    /// Allocates a new reusable encoder workspace.
    #[must_use]
    pub fn new() -> Self {
        Self {
            left_bufs: (0..14).map(|_| vec![0u8; BLOCK_LEN + 8]).collect(),
            right_bufs: (0..14).map(|_| vec![0u8; BLOCK_LEN + 8]).collect(),
            bm_words: [0u64; MAX_WORDS_PER_BLK],
            s0_words: [0u64; MAX_WORDS_PER_BLK],
            s1_words: [0u64; MAX_WORDS_PER_BLK],
            tmp_o0: Vec::with_capacity(2048),
            tmp_o1: Vec::with_capacity(2048),
        }
    }
}

/// Reusable scratch buffers for decoding PIVCO++ v3 streams without per-call allocations.
pub struct PpDecodeWorkspace {
    bm_bufs: Vec<Vec<u8>>,
    bm_words: [u64; MAX_WORDS_PER_BLK],
    sym_bufs: Vec<Vec<u8>>,
    classes: Vec<u8>,
    o1_s0: [u64; MAX_WORDS_PER_BLK],
    o1_s1: [u64; MAX_WORDS_PER_BLK],
    o1_root_bm: [u64; MAX_WORDS_PER_BLK],
}

impl Default for PpDecodeWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl PpDecodeWorkspace {
    /// Allocates a new reusable decoder workspace.
    #[must_use]
    pub fn new() -> Self {
        Self {
            bm_bufs: (0..14).map(|_| vec![0u8; MAX_WORDS_PER_BLK * 8]).collect(),
            bm_words: [0u64; MAX_WORDS_PER_BLK],
            sym_bufs: (0..14)
                .map(|_| vec![0u8; BLOCK_LEN + MERGE_SLACK * 2])
                .collect(),
            classes: vec![0u8; MAX_RRR_TILES],
            o1_s0: [0u64; MAX_WORDS_PER_BLK],
            o1_s1: [0u64; MAX_WORDS_PER_BLK],
            o1_root_bm: [0u64; MAX_WORDS_PER_BLK],
        }
    }
}

#[inline]
fn words_to_le_bytes(words: &[u64], n_bytes: usize, out: &mut [u8]) {
    let full_words = n_bytes >> 3;
    let (chunks, _) = out[..full_words * 8].as_chunks_mut::<8>();
    for (dst, &w) in chunks.iter_mut().zip(&words[..full_words]) {
        *dst = w.to_le_bytes();
    }
    let rem = n_bytes & 7;
    if rem > 0 {
        let last = words[full_words].to_le_bytes();
        out[full_words * 8..n_bytes].copy_from_slice(&last[..rem]);
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_subtree_o0_v3(
    nodes: &[WtNodeFast],
    sym_code: &[u16; 256],
    sym_code_aligned: &[u16; 256],
    node_idx: u16,
    syms: &[u8],
    depth: usize,
    use_hysteresis: bool,
    out: &mut Vec<u8>,
    ws: &mut PpEncodeWorkspace,
) {
    let n = syms.len();
    if n == 0 {
        return;
    }
    match nodes[usize::from(node_idx)] {
        WtNodeFast::Leaf(_) => {}
        WtNodeFast::Flat { depth: flat_d, .. } => {
            pack_flat_codes(flat_d, syms, sym_code, out);
        }
        WtNodeFast::Internal { left, right } => {
            let shift = 15 - depth;
            let mut left_buf = core::mem::take(&mut ws.left_bufs[depth]);
            let mut right_buf = core::mem::take(&mut ws.right_bufs[depth]);

            let (lc, rc) = split_syms(
                syms,
                sym_code_aligned,
                shift,
                &mut left_buf,
                &mut right_buf,
                &mut ws.bm_words,
            );

            let need_n_right = !matches!(nodes[usize::from(left)], WtNodeFast::Leaf(_))
                || !matches!(nodes[usize::from(right)], WtNodeFast::Leaf(_));
            if need_n_right {
                write_count(out, n, rc);
            }
            encode_stream_dual_v3(&ws.bm_words, n, Some(rc), use_hysteresis, out);

            if !matches!(nodes[usize::from(left)], WtNodeFast::Leaf(_)) {
                encode_subtree_o0_v3(
                    nodes,
                    sym_code,
                    sym_code_aligned,
                    left,
                    &left_buf[..lc],
                    depth + 1,
                    use_hysteresis,
                    out,
                    ws,
                );
            }
            if !matches!(nodes[usize::from(right)], WtNodeFast::Leaf(_)) {
                encode_subtree_o0_v3(
                    nodes,
                    sym_code,
                    sym_code_aligned,
                    right,
                    &right_buf[..rc],
                    depth + 1,
                    use_hysteresis,
                    out,
                    ws,
                );
            }

            ws.left_bufs[depth] = left_buf;
            ws.right_bufs[depth] = right_buf;
        }
    }
}

fn encode_block_v3(
    tree: &WtTreeV3,
    blk: &[u8],
    config: PivcoPpConfig,
    out: &mut Vec<u8>,
    ws: &mut PpEncodeWorkspace,
) -> bool {
    let WtNodeFast::Internal { left, right } = tree.nodes[usize::from(tree.root)] else {
        return false;
    };
    let n = blk.len();
    let n_words = n.div_ceil(64);

    let mut left_buf = core::mem::take(&mut ws.left_bufs[0]);
    let mut right_buf = core::mem::take(&mut ws.right_bufs[0]);

    let (lc, rc) = split_syms(
        blk,
        &tree.sym_code_aligned,
        15,
        &mut left_buf,
        &mut right_buf,
        &mut ws.bm_words,
    );

    let need_n_right = !matches!(tree.nodes[usize::from(left)], WtNodeFast::Leaf(_))
        || !matches!(tree.nodes[usize::from(right)], WtNodeFast::Leaf(_));

    ws.tmp_o0.clear();
    if need_n_right {
        write_count(&mut ws.tmp_o0, n, rc);
    }
    encode_stream_dual_v3(
        &ws.bm_words,
        n,
        Some(rc),
        config.use_hysteresis,
        &mut ws.tmp_o0,
    );

    let mut use_o1 = false;
    if config.enable_order1 && rc > 0 && rc < n {
        let mut same_11 = 0usize;
        let mut prev_msb = 0u64;
        for &w in &ws.bm_words[..n_words] {
            let shifted = (w << 1) | prev_msb;
            same_11 += (w & shifted).count_ones() as usize;
            prev_msb = w >> 63;
        }
        let s1_est = rc as u64;
        let s0_est = (n - rc) as u64;
        let s0_ones_est = (rc - same_11) as u64;
        let lhs = (same_11 as u64) * s0_est;
        let rhs = s0_ones_est * s1_est;
        let diff = lhs.abs_diff(rhs);
        let prod = s0_est * s1_est;

        if diff * 16 >= prod {
            let num_lanes = n.div_ceil(O1_LANE_LEN).min(O1_LANES);
            ws.s0_words[..n_words].fill(0);
            ws.s1_words[..n_words].fill(0);
            let mut s0_len = 0usize;
            let mut s1_len = 0usize;
            let mut s0_ones = 0usize;
            let mut s1_ones = 0usize;
            let mut lane_s1_starts = [0u16; O1_LANES];
            let mut last_b0_mask = 0u8;

            for lane in 0..num_lanes {
                lane_s1_starts[lane] = s1_len as u16;
                let l_start = lane * O1_LANE_LEN;
                let l_end = (l_start + O1_LANE_LEN).min(n);
                let mut ctx1 = 0usize;
                for i in l_start..l_end {
                    let b0 = ((ws.bm_words[i >> 6] >> (i & 63)) & 1) as usize;
                    if ctx1 == 0 {
                        ws.s0_words[s0_len >> 6] |= (b0 as u64) << (s0_len & 63);
                        s0_len += 1;
                        s0_ones += b0;
                    } else {
                        ws.s1_words[s1_len >> 6] |= (b0 as u64) << (s1_len & 63);
                        s1_len += 1;
                        s1_ones += b0;
                    }
                    ctx1 = b0;
                }
                if lane + 1 < num_lanes && ctx1 != 0 {
                    last_b0_mask |= 1u8 << lane;
                }
            }

            ws.tmp_o1.clear();
            ws.tmp_o1.push(num_lanes as u8);
            ws.tmp_o1.push(last_b0_mask);
            ws.tmp_o1.extend_from_slice(&(rc as u16).to_le_bytes());
            ws.tmp_o1.extend_from_slice(&(s0_len as u16).to_le_bytes());
            for lane in 1..num_lanes {
                ws.tmp_o1
                    .extend_from_slice(&lane_s1_starts[lane].to_le_bytes());
            }
            encode_stream_dual_v3(&ws.s0_words, s0_len, Some(s0_ones), false, &mut ws.tmp_o1);
            encode_stream_dual_v3(&ws.s1_words, s1_len, Some(s1_ones), false, &mut ws.tmp_o1);
            if ws.tmp_o1.len() + (ws.tmp_o0.len() >> 6) < ws.tmp_o0.len() {
                use_o1 = true;
            }
        }
    }

    if use_o1 {
        out.push(1);
        out.extend_from_slice(&ws.tmp_o1);
    } else {
        out.push(0);
        out.extend_from_slice(&ws.tmp_o0);
    }

    if !matches!(tree.nodes[usize::from(left)], WtNodeFast::Leaf(_)) {
        encode_subtree_o0_v3(
            &tree.nodes,
            &tree.sym_code,
            &tree.sym_code_aligned,
            left,
            &left_buf[..lc],
            1,
            config.use_hysteresis,
            out,
            ws,
        );
    }
    if !matches!(tree.nodes[usize::from(right)], WtNodeFast::Leaf(_)) {
        encode_subtree_o0_v3(
            &tree.nodes,
            &tree.sym_code,
            &tree.sym_code_aligned,
            right,
            &right_buf[..rc],
            1,
            config.use_hysteresis,
            out,
            ws,
        );
    }

    ws.left_bufs[0] = left_buf;
    ws.right_bufs[0] = right_buf;
    use_o1
}

fn validate_stream_checked(src: &[u8], pos: &mut usize, n_bits: usize) -> Result<usize> {
    if *pos >= src.len() {
        return Err(pivco_err!("truncated stream tag"));
    }
    let tag = src[*pos];
    *pos += 1;
    match tag {
        0 => Ok(0),
        1 => Ok(n_bits),
        2 => {
            let raw_bytes = n_bits.div_ceil(8);
            let end = pos
                .checked_add(raw_bytes)
                .ok_or_else(|| pivco_err!("Raw bitmap length overflow"))?;
            if end > src.len() {
                return Err(pivco_err!("truncated Raw bitmap stream"));
            }
            let slice = &src[*pos..end];
            *pos = end;
            Ok(popcount_bits(slice, n_bits))
        }
        3 | 4 => {
            let rrr_len = usize::from(read_u16_checked(src, pos)?);
            let end = pos
                .checked_add(rrr_len)
                .ok_or_else(|| pivco_err!("RRR stream length overflow"))?;
            if end > src.len() {
                return Err(pivco_err!("truncated RRR stream payload"));
            }
            let slice = &src[*pos..end];
            *pos = end;
            validate_rrr15_checked(slice, n_bits, tag == 3)
        }
        _ => Err(pivco_err!("invalid StreamTag: {tag}")),
    }
}

fn validate_subtree_o0_checked(
    nodes: &[WtNodeFast],
    node_idx: u16,
    n: usize,
    src: &[u8],
    pos: &mut usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    match nodes[usize::from(node_idx)] {
        WtNodeFast::Leaf(_) => Ok(()),
        WtNodeFast::Flat { depth, .. } => {
            let nbytes = (n * usize::from(depth)).div_ceil(8);
            let end = pos
                .checked_add(nbytes)
                .ok_or_else(|| pivco_err!("Flat node payload length overflow"))?;
            if end > src.len() {
                return Err(pivco_err!("truncated Flat node payload"));
            }
            *pos = end;
            Ok(())
        }
        WtNodeFast::Internal { left, right } => {
            let need_n_right = !matches!(nodes[usize::from(left)], WtNodeFast::Leaf(_))
                || !matches!(nodes[usize::from(right)], WtNodeFast::Leaf(_));
            let n_right_hdr = if need_n_right {
                read_count_checked(src, pos, n)?
            } else {
                0
            };
            if n_right_hdr > n {
                return Err(pivco_err!("n_right exceeds node count"));
            }
            let actual_ones = validate_stream_checked(src, pos, n)?;
            if need_n_right {
                if actual_ones != n_right_hdr {
                    return Err(pivco_err!("n_right does not match bitmap popcount"));
                }
                let n_left = n - n_right_hdr;
                if !matches!(nodes[usize::from(left)], WtNodeFast::Leaf(_)) {
                    validate_subtree_o0_checked(nodes, left, n_left, src, pos)?;
                }
                if !matches!(nodes[usize::from(right)], WtNodeFast::Leaf(_)) {
                    validate_subtree_o0_checked(nodes, right, n_right_hdr, src, pos)?;
                }
            }
            Ok(())
        }
    }
}

fn validate_block_o1_checked(
    tree: &WtTreeV3,
    n: usize,
    src: &[u8],
    pos: &mut usize,
    ws: &mut PpDecodeWorkspace,
) -> Result<()> {
    let WtNodeFast::Internal { left, right } = tree.nodes[usize::from(tree.root)] else {
        return Err(pivco_err!("Order-1 mode on non-internal root"));
    };
    if pos.checked_add(6).is_none_or(|end| end > src.len()) {
        return Err(pivco_err!("truncated Order-1 block header"));
    }
    let num_lanes = usize::from(src[*pos]);
    let last_b0_mask = src[*pos + 1];
    let n_right = usize::from(u16::from_le_bytes([src[*pos + 2], src[*pos + 3]]));
    let s0_len = usize::from(u16::from_le_bytes([src[*pos + 4], src[*pos + 5]]));
    *pos += 6;

    let expected_lanes = n.div_ceil(O1_LANE_LEN).min(O1_LANES);
    if num_lanes == 0 || num_lanes != expected_lanes {
        return Err(pivco_err!("invalid Order-1 num_lanes"));
    }
    if n_right > n || s0_len > n {
        return Err(pivco_err!("invalid Order-1 n_right or s0_len"));
    }
    let s1_len = n - s0_len;

    let mut lane_s1_starts = [0usize; O1_LANES];
    for lane in 1..num_lanes {
        let val = usize::from(read_u16_checked(src, pos)?);
        if val < lane_s1_starts[lane - 1] || val > s1_len {
            return Err(pivco_err!("invalid Order-1 lane_s1_starts"));
        }
        let l_start = lane * O1_LANE_LEN;
        if val > l_start || l_start - val > s0_len {
            return Err(pivco_err!("invalid Order-1 lane_s0_start"));
        }
        lane_s1_starts[lane] = val;
    }

    let s0_stream_start = *pos;
    let s0_ones = validate_stream_checked(src, pos, s0_len)?;
    let s1_stream_start = *pos;
    let s1_ones = validate_stream_checked(src, pos, s1_len)?;

    if s0_ones + s1_ones != n_right {
        return Err(pivco_err!("Order-1 s0_ones + s1_ones != n_right"));
    }

    let mut p0 = s0_stream_start;
    let s0 =
        decode_stream_to_u64_slice(src, &mut p0, s0_len, s0_len, &mut ws.o1_s0, &mut ws.classes);
    let mut p1 = s1_stream_start;
    let s1 =
        decode_stream_to_u64_slice(src, &mut p1, s1_len, s1_len, &mut ws.o1_s1, &mut ws.classes);

    let mut total_ones = 0usize;
    for lane in 0..num_lanes {
        let l_start = lane * O1_LANE_LEN;
        let l_end = (l_start + O1_LANE_LEN).min(n);
        let l_len = l_end - l_start;
        let mut c1 = lane_s1_starts[lane];
        let mut c0 = l_start - c1;
        let expected_c1_end = if lane + 1 < num_lanes {
            lane_s1_starts[lane + 1]
        } else {
            s1_len
        };
        let expected_c0_end = l_end - expected_c1_end;
        let mut ctx = 0usize;
        for _ in 0..l_len {
            let bit = if ctx == 0 {
                if c0 >= s0_len {
                    return Err(pivco_err!("Order-1 lane s0 cursor overrun"));
                }
                let b = ((s0[c0 >> 6] >> (c0 & 63)) & 1) as usize;
                c0 += 1;
                b
            } else {
                if c1 >= s1_len {
                    return Err(pivco_err!("Order-1 lane s1 cursor overrun"));
                }
                let b = ((s1[c1 >> 6] >> (c1 & 63)) & 1) as usize;
                c1 += 1;
                b
            };
            total_ones += bit;
            ctx = bit;
        }
        if c0 != expected_c0_end || c1 != expected_c1_end {
            return Err(pivco_err!("Order-1 lane cursor end mismatch"));
        }
        if lane + 1 < num_lanes {
            let mask_bit = usize::from((last_b0_mask >> lane) & 1);
            if mask_bit != ctx {
                return Err(pivco_err!("Order-1 last_b0_mask mismatch"));
            }
        }
    }
    if total_ones != n_right {
        return Err(pivco_err!("Order-1 reconstructed ones != n_right"));
    }

    let n_left = n - n_right;
    if !matches!(tree.nodes[usize::from(left)], WtNodeFast::Leaf(_)) {
        validate_subtree_o0_checked(&tree.nodes, left, n_left, src, pos)?;
    }
    if !matches!(tree.nodes[usize::from(right)], WtNodeFast::Leaf(_)) {
        validate_subtree_o0_checked(&tree.nodes, right, n_right, src, pos)?;
    }
    Ok(())
}

#[inline]
fn skip_stream(src: &[u8], pos: &mut usize, n_bits: usize) -> (u8, usize, usize) {
    let tag = src[*pos];
    *pos += 1;
    match tag {
        0 | 1 => (tag, *pos, 0),
        2 => {
            let raw_bytes = n_bits.div_ceil(8);
            let start = *pos;
            *pos += raw_bytes;
            (tag, start, raw_bytes)
        }
        3 | 4 => {
            let rrr_len = usize::from(u16::from_le_bytes([src[*pos], src[*pos + 1]]));
            *pos += 2;
            let start = *pos;
            *pos += rrr_len;
            (tag, start, rrr_len)
        }
        _ => {
            debug_assert!(false, "validated StreamTag");
            (0, *pos, 0)
        }
    }
}

#[inline]
fn stream_bit_and_rank1_fast(
    src: &[u8],
    tag: u8,
    start: usize,
    len: usize,
    n_bits: usize,
    bit_pos: usize,
) -> (bool, usize) {
    match tag {
        0 => (false, 0),
        1 => (true, bit_pos),
        2 => {
            let slice = &src[start..start + len];
            let rank1 = popcount_bits(slice, bit_pos);
            let bit = ((slice[bit_pos >> 3] >> (bit_pos & 7)) & 1) != 0;
            (bit, rank1)
        }
        3 => rrr15_bit_and_rank1_fast(&src[start..start + len], n_bits, bit_pos, true),
        4 => rrr15_bit_and_rank1_fast(&src[start..start + len], n_bits, bit_pos, false),
        _ => {
            debug_assert!(false, "validated StreamTag");
            (false, 0)
        }
    }
}

#[inline]
fn stream_rank1_fast(
    src: &[u8],
    tag: u8,
    start: usize,
    len: usize,
    n_bits: usize,
    prefix_len: usize,
) -> usize {
    if prefix_len == 0 {
        return 0;
    }
    match tag {
        0 => 0,
        1 => prefix_len,
        2 => popcount_bits(&src[start..start + len], prefix_len),
        3 => rrr15_rank1_fast(&src[start..start + len], n_bits, prefix_len, true),
        4 => rrr15_rank1_fast(&src[start..start + len], n_bits, prefix_len, false),
        _ => {
            debug_assert!(false, "validated StreamTag");
            0
        }
    }
}

#[inline]
fn decode_stream_to_u64_slice<'a>(
    src: &[u8],
    pos: &mut usize,
    n_bits: usize,
    limit_bits: usize,
    out_words: &'a mut [u64; MAX_WORDS_PER_BLK],
    classes: &mut [u8],
) -> &'a [u64] {
    let tag = src[*pos];
    *pos += 1;
    match tag {
        0 => &ZERO_WORDS,
        1 => &ONES_WORDS,
        2 => {
            let raw_bytes = n_bits.div_ceil(8);
            let eff_bytes = limit_bits.min(n_bits).div_ceil(8);
            let base = *pos;
            let (chunks, rem) = src[base..base + eff_bytes].as_chunks::<8>();
            for (dst, &chunk) in out_words.iter_mut().zip(chunks) {
                *dst = u64::from_le_bytes(chunk);
            }
            if !rem.is_empty() {
                let mut last = [0u8; 8];
                last[..rem.len()].copy_from_slice(rem);
                out_words[chunks.len()] = u64::from_le_bytes(last);
            }
            *pos += raw_bytes;
            &out_words[..]
        }
        3 | 4 => {
            let rrr_len = usize::from(u16::from_le_bytes([src[*pos], src[*pos + 1]]));
            *pos += 2;
            let slice = &src[*pos..*pos + rrr_len];
            *pos += rrr_len;
            decode_bitmap_rrr15_fast(slice, n_bits, limit_bits, tag == 3, out_words, classes);
            &out_words[..]
        }
        _ => {
            debug_assert!(false, "validated StreamTag");
            &ZERO_WORDS
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn merge_root_children(
    nodes: &[WtNodeFast],
    left: u16,
    right: u16,
    n: usize,
    n_right: usize,
    bm_bytes: &[u8],
    depth: usize,
    src: &[u8],
    pos: &mut usize,
    out: &mut [u8],
    ws: &mut PpDecodeWorkspace,
) {
    let left_node = nodes[usize::from(left)];
    let right_node = nodes[usize::from(right)];
    match (left_node, right_node) {
        (WtNodeFast::Leaf(ls), WtNodeFast::Leaf(rs)) => {
            merge_cst_cst(bm_bytes, n, ls, rs, out);
        }
        (WtNodeFast::Leaf(ls), _) => {
            let mut right_buf = core::mem::take(&mut ws.sym_bufs[depth]);
            decode_subtree_o0_fast(
                nodes,
                right,
                n_right,
                depth + 1,
                src,
                pos,
                &mut right_buf[..n_right],
                ws,
            );
            merge_cst_side::<false>(bm_bytes, n, ls, &right_buf, n_right + MERGE_SLACK, out);
            ws.sym_bufs[depth] = right_buf;
        }
        (_, WtNodeFast::Leaf(rs)) => {
            let n_left = n - n_right;
            let mut left_buf = core::mem::take(&mut ws.sym_bufs[depth]);
            decode_subtree_o0_fast(
                nodes,
                left,
                n_left,
                depth + 1,
                src,
                pos,
                &mut left_buf[..n_left],
                ws,
            );
            merge_cst_side::<true>(bm_bytes, n, rs, &left_buf, n_left + MERGE_SLACK, out);
            ws.sym_bufs[depth] = left_buf;
        }
        (_, _) => {
            let n_left = n - n_right;
            let mut combined = core::mem::take(&mut ws.sym_bufs[depth]);
            let r_start = n_left + MERGE_SLACK;
            let (left_part, right_part) = combined.split_at_mut(r_start);
            decode_subtree_o0_fast(
                nodes,
                left,
                n_left,
                depth + 1,
                src,
                pos,
                &mut left_part[..n_left],
                ws,
            );
            decode_subtree_o0_fast(
                nodes,
                right,
                n_right,
                depth + 1,
                src,
                pos,
                &mut right_part[..n_right],
                ws,
            );
            merge_vec_vec(
                bm_bytes,
                n,
                left_part,
                n_left + MERGE_SLACK,
                right_part,
                n_right + MERGE_SLACK,
                out,
            );
            ws.sym_bufs[depth] = combined;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn decode_subtree_o0_fast(
    nodes: &[WtNodeFast],
    node_idx: u16,
    n: usize,
    depth: usize,
    src: &[u8],
    pos: &mut usize,
    out: &mut [u8],
    ws: &mut PpDecodeWorkspace,
) {
    if n == 0 {
        return;
    }
    match nodes[usize::from(node_idx)] {
        WtNodeFast::Leaf(sym) => {
            out[..n].fill(sym);
        }
        WtNodeFast::Flat {
            depth: flat_d,
            ref c2s,
        } => {
            let nbytes = (n * usize::from(flat_d)).div_ceil(8);
            let packed = &src[*pos..*pos + nbytes];
            *pos += nbytes;
            unpack_flat(flat_d, n, packed, c2s, out);
        }
        WtNodeFast::Internal { left, right } => {
            let need_n_right = !matches!(nodes[usize::from(left)], WtNodeFast::Leaf(_))
                || !matches!(nodes[usize::from(right)], WtNodeFast::Leaf(_));
            let n_right_hdr = if need_n_right {
                read_count(src, pos, n)
            } else {
                0
            };

            let tag = src[*pos];
            *pos += 1;

            if tag == StreamTag::AllZero as u8 {
                decode_subtree_o0_fast(nodes, left, n, depth + 1, src, pos, out, ws);
                return;
            }
            if tag == StreamTag::AllOne as u8 {
                decode_subtree_o0_fast(nodes, right, n, depth + 1, src, pos, out, ws);
                return;
            }

            if tag == StreamTag::Raw as u8 {
                let raw_bytes = n.div_ceil(8);
                let start = *pos;
                *pos += raw_bytes;
                let bm_bytes = &src[start..start + raw_bytes];
                merge_root_children(
                    nodes,
                    left,
                    right,
                    n,
                    n_right_hdr,
                    bm_bytes,
                    depth,
                    src,
                    pos,
                    out,
                    ws,
                );
            } else {
                let rrr_len = usize::from(u16::from_le_bytes([src[*pos], src[*pos + 1]]));
                *pos += 2;
                let slice = &src[*pos..*pos + rrr_len];
                *pos += rrr_len;
                decode_bitmap_rrr15_fast(slice, n, n, tag == 3, &mut ws.bm_words, &mut ws.classes);
                let n_bytes = n.div_ceil(8);
                let mut bm_buf = core::mem::take(&mut ws.bm_bufs[depth]);
                words_to_le_bytes(&ws.bm_words, n_bytes, &mut bm_buf);
                merge_root_children(
                    nodes,
                    left,
                    right,
                    n,
                    n_right_hdr,
                    &bm_buf[..n_bytes],
                    depth,
                    src,
                    pos,
                    out,
                    ws,
                );
                ws.bm_bufs[depth] = bm_buf;
            }
        }
    }
}

fn skip_subtree_o0_fast(
    nodes: &[WtNodeFast],
    node_idx: u16,
    n: usize,
    src: &[u8],
    pos: &mut usize,
) {
    if n == 0 {
        return;
    }
    match nodes[usize::from(node_idx)] {
        WtNodeFast::Leaf(_) => {}
        WtNodeFast::Flat { depth, .. } => {
            *pos += (n * usize::from(depth)).div_ceil(8);
        }
        WtNodeFast::Internal { left, right } => {
            let need_n_right = !matches!(nodes[usize::from(left)], WtNodeFast::Leaf(_))
                || !matches!(nodes[usize::from(right)], WtNodeFast::Leaf(_));
            let n_right = if need_n_right {
                read_count(src, pos, n)
            } else {
                0
            };
            skip_stream(src, pos, n);
            if need_n_right {
                let n_left = n - n_right;
                if !matches!(nodes[usize::from(left)], WtNodeFast::Leaf(_)) {
                    skip_subtree_o0_fast(nodes, left, n_left, src, pos);
                }
                if !matches!(nodes[usize::from(right)], WtNodeFast::Leaf(_)) {
                    skip_subtree_o0_fast(nodes, right, n_right, src, pos);
                }
            }
        }
    }
}

fn ra_subtree_o0_fast(
    nodes: &[WtNodeFast],
    mut node_idx: u16,
    mut n: usize,
    mut row: usize,
    src: &[u8],
    pos: &mut usize,
) -> u8 {
    loop {
        match nodes[usize::from(node_idx)] {
            WtNodeFast::Leaf(sym) => return sym,
            WtNodeFast::Flat { depth, ref c2s } => {
                let nbytes = (n * usize::from(depth)).div_ceil(8);
                let packed = &src[*pos..*pos + nbytes];
                return decode_flat_at(packed, usize::from(depth), row, c2s);
            }
            WtNodeFast::Internal { left, right } => {
                let need_n_right = !matches!(nodes[usize::from(left)], WtNodeFast::Leaf(_))
                    || !matches!(nodes[usize::from(right)], WtNodeFast::Leaf(_));
                let n_right = if need_n_right {
                    read_count(src, pos, n)
                } else {
                    0
                };
                let (tag, start, len) = skip_stream(src, pos, n);
                let (bit, rank1) = stream_bit_and_rank1_fast(src, tag, start, len, n, row);
                if bit {
                    if !matches!(nodes[usize::from(left)], WtNodeFast::Leaf(_)) {
                        let n_left = n - n_right;
                        skip_subtree_o0_fast(nodes, left, n_left, src, pos);
                    }
                    node_idx = right;
                    n = n_right;
                    row = rank1;
                } else {
                    let n_left = n - n_right;
                    node_idx = left;
                    n = n_left;
                    row -= rank1;
                }
            }
        }
    }
}

fn prefix_ebits_o0_fast(
    nodes: &[WtNodeFast],
    uniform_ebits: &[Option<u8>],
    node_idx: u16,
    n: usize,
    prefix_len: usize,
    src: &[u8],
    pos: &mut usize,
) -> usize {
    if prefix_len == 0 || n == 0 {
        return 0;
    }
    if let Some(eb) = uniform_ebits[usize::from(node_idx)] {
        return prefix_len * usize::from(eb);
    }
    match nodes[usize::from(node_idx)] {
        WtNodeFast::Leaf(sym) => prefix_len * usize::from(POW2_LUT[usize::from(sym)].ebits),
        WtNodeFast::Flat { depth, ref c2s } => {
            let nbytes = (n * usize::from(depth)).div_ceil(8);
            let packed = &src[*pos..*pos + nbytes];
            *pos += nbytes;
            let mut sum = 0usize;
            for i in 0..prefix_len {
                let sym = decode_flat_at(packed, usize::from(depth), i, c2s);
                sum += usize::from(POW2_LUT[usize::from(sym)].ebits);
            }
            sum
        }
        WtNodeFast::Internal { left, right } => {
            let need_n_right = !matches!(nodes[usize::from(left)], WtNodeFast::Leaf(_))
                || !matches!(nodes[usize::from(right)], WtNodeFast::Leaf(_));
            let n_right = if need_n_right {
                read_count(src, pos, n)
            } else {
                0
            };
            let n_left = n - n_right;
            let (tag, start, len) = skip_stream(src, pos, n);
            let p_right = stream_rank1_fast(src, tag, start, len, n, prefix_len);
            let p_left = prefix_len - p_right;

            let mut sum = 0usize;
            if p_left > 0 {
                if let Some(eb) = uniform_ebits[usize::from(left)] {
                    sum += p_left * usize::from(eb);
                    if p_right > 0 && uniform_ebits[usize::from(right)].is_none() {
                        skip_subtree_o0_fast(nodes, left, n_left, src, pos);
                    }
                } else {
                    let save = *pos;
                    sum +=
                        prefix_ebits_o0_fast(nodes, uniform_ebits, left, n_left, p_left, src, pos);
                    if p_right > 0 && uniform_ebits[usize::from(right)].is_none() {
                        *pos = save;
                        skip_subtree_o0_fast(nodes, left, n_left, src, pos);
                    }
                }
            } else if p_right > 0 && uniform_ebits[usize::from(right)].is_none() {
                skip_subtree_o0_fast(nodes, left, n_left, src, pos);
            }

            if p_right > 0 {
                if let Some(eb) = uniform_ebits[usize::from(right)] {
                    sum += p_right * usize::from(eb);
                } else {
                    sum += prefix_ebits_o0_fast(
                        nodes,
                        uniform_ebits,
                        right,
                        n_right,
                        p_right,
                        src,
                        pos,
                    );
                }
            }
            sum
        }
    }
}

#[inline]
fn reconstruct_lane_64b(
    s0: &[u64],
    s1: &[u64],
    c0: &mut usize,
    c1: &mut usize,
    ctx: &mut usize,
) -> u64 {
    let mut out_w = 0u64;
    let mut i0 = *c0;
    let mut i1 = *c1;
    let mut st = *ctx;
    let mut bit_idx = 0usize;

    while bit_idx < 64 {
        if st == 0 {
            let word = s0[i0 >> 6] >> (i0 & 63);
            let avail = (64 - (i0 & 63)).min(64 - bit_idx);
            let zeros = (word.trailing_zeros() as usize).min(avail);
            if zeros > 0 {
                i0 += zeros;
                bit_idx += zeros;
            } else {
                out_w |= 1u64 << bit_idx;
                i0 += 1;
                bit_idx += 1;
                st = 1;
            }
        } else {
            let word = s1[i1 >> 6] >> (i1 & 63);
            let avail = (64 - (i1 & 63)).min(64 - bit_idx);
            let ones = ((!word).trailing_zeros() as usize).min(avail);
            if ones > 0 {
                let mask = if ones == 64 {
                    u64::MAX
                } else {
                    (1u64 << ones) - 1
                };
                out_w |= mask << bit_idx;
                i1 += ones;
                bit_idx += ones;
            } else {
                i1 += 1;
                bit_idx += 1;
                st = 0;
            }
        }
    }

    *c0 = i0;
    *c1 = i1;
    *ctx = st;
    out_w
}

fn decode_block_o1_fast(
    tree: &WtTreeV3,
    n: usize,
    src: &[u8],
    pos: &mut usize,
    out: &mut [u8],
    ws: &mut PpDecodeWorkspace,
) {
    let WtNodeFast::Internal { left, right } = tree.nodes[usize::from(tree.root)] else {
        if let WtNodeFast::Leaf(sym) = tree.nodes[usize::from(tree.root)] {
            out[..n].fill(sym);
        }
        return;
    };

    let num_lanes = usize::from(src[*pos]);
    let n_right = usize::from(u16::from_le_bytes([src[*pos + 2], src[*pos + 3]]));
    let s0_len = usize::from(u16::from_le_bytes([src[*pos + 4], src[*pos + 5]]));
    let s1_len = n - s0_len;
    *pos += 6;

    let mut lane_s1_starts = [0usize; O1_LANES];
    for lane in 1..num_lanes {
        lane_s1_starts[lane] = usize::from(u16::from_le_bytes([src[*pos], src[*pos + 1]]));
        *pos += 2;
    }

    let s0 = decode_stream_to_u64_slice(src, pos, s0_len, s0_len, &mut ws.o1_s0, &mut ws.classes);
    let s1 = decode_stream_to_u64_slice(src, pos, s1_len, s1_len, &mut ws.o1_s1, &mut ws.classes);

    let words_per_lane = O1_LANE_LEN / 64;
    let root_bm = &mut ws.o1_root_bm;

    if num_lanes == O1_LANES && n == BLOCK_LEN {
        for pair in 0..(O1_LANES / 2) {
            let la = pair * 2;
            let lb = la + 1;
            let mut c1a = lane_s1_starts[la];
            let mut c0a = la * O1_LANE_LEN - c1a;
            let mut state_even = 0usize;
            let mut c1b = lane_s1_starts[lb];
            let mut c0b = lb * O1_LANE_LEN - c1b;
            let mut state_odd = 0usize;
            let base_a = la * words_per_lane;
            let base_b = lb * words_per_lane;
            for wi in 0..words_per_lane {
                root_bm[base_a + wi] =
                    reconstruct_lane_64b(s0, s1, &mut c0a, &mut c1a, &mut state_even);
                root_bm[base_b + wi] =
                    reconstruct_lane_64b(s0, s1, &mut c0b, &mut c1b, &mut state_odd);
            }
        }
    } else {
        for lane in 0..num_lanes {
            let l_start = lane * O1_LANE_LEN;
            let l_end = (l_start + O1_LANE_LEN).min(n);
            let l_len = l_end - l_start;
            let mut c1 = lane_s1_starts[lane];
            let mut c0 = l_start - c1;
            let mut ctx = 0usize;
            let full_w = l_len >> 6;
            let base_w = lane * words_per_lane;
            for wi in 0..full_w {
                root_bm[base_w + wi] = reconstruct_lane_64b(s0, s1, &mut c0, &mut c1, &mut ctx);
            }
            let rem = l_len & 63;
            if rem > 0 {
                let mut w_out = 0u64;
                for b in 0..rem {
                    let bit = if ctx == 0 {
                        let bit = ((s0[c0 >> 6] >> (c0 & 63)) & 1) as usize;
                        c0 += 1;
                        bit
                    } else {
                        let bit = ((s1[c1 >> 6] >> (c1 & 63)) & 1) as usize;
                        c1 += 1;
                        bit
                    };
                    if bit != 0 {
                        w_out |= 1u64 << b;
                    }
                    ctx = bit;
                }
                root_bm[base_w + full_w] = w_out;
            }
        }
    }

    let n_bytes = n.div_ceil(8);
    let mut bm_buf = core::mem::take(&mut ws.bm_bufs[0]);
    words_to_le_bytes(&ws.o1_root_bm, n_bytes, &mut bm_buf);
    merge_root_children(
        &tree.nodes,
        left,
        right,
        n,
        n_right,
        &bm_buf[..n_bytes],
        0,
        src,
        pos,
        out,
        ws,
    );
    ws.bm_bufs[0] = bm_buf;
}

#[inline]
fn o1_root_bit_and_rank1(
    n: usize,
    row: usize,
    src: &[u8],
    pos: &mut usize,
) -> (usize, bool, usize) {
    let num_lanes = usize::from(src[*pos]);
    let last_b0_mask = src[*pos + 1];
    let n_right = usize::from(u16::from_le_bytes([src[*pos + 2], src[*pos + 3]]));
    let s0_len = usize::from(u16::from_le_bytes([src[*pos + 4], src[*pos + 5]]));
    let s1_len = n - s0_len;
    *pos += 6;

    let target_lane = row / O1_LANE_LEN;
    let in_lane = row % O1_LANE_LEN;
    let l_start = target_lane * O1_LANE_LEN;
    let l_end = (l_start + O1_LANE_LEN).min(n);

    let mut s1_start = 0usize;
    let mut s1_end = s1_len;
    if num_lanes > 1 {
        if target_lane > 0 {
            let off = *pos + (target_lane - 1) * 2;
            s1_start = usize::from(u16::from_le_bytes([src[off], src[off + 1]]));
        }
        if target_lane + 1 < num_lanes {
            let off = *pos + target_lane * 2;
            s1_end = usize::from(u16::from_le_bytes([src[off], src[off + 1]]));
        }
        *pos += (num_lanes - 1) * 2;
    }
    let s0_start = l_start - s1_start;
    let s0_end = l_end - s1_end;

    let prev_last_ones = (last_b0_mask & ((1u8 << target_lane) - 1)).count_ones() as usize;
    let mut rank1 = s1_start + prev_last_ones;

    let mut s0_buf = [0u64; MAX_WORDS_PER_BLK];
    let mut s1_buf = [0u64; MAX_WORDS_PER_BLK];
    let mut classes = [0u8; MAX_RRR_TILES];

    let s0 = decode_stream_to_u64_slice(src, pos, s0_len, s0_end, &mut s0_buf, &mut classes);
    let s1 = decode_stream_to_u64_slice(src, pos, s1_len, s1_end, &mut s1_buf, &mut classes);

    let mut c0 = s0_start;
    let mut c1 = s1_start;
    let mut st = 0usize;
    let mut step = 0usize;
    while step < in_lane {
        let rem = in_lane - step;
        if st == 0 {
            let word = s0[c0 >> 6] >> (c0 & 63);
            let avail = (64 - (c0 & 63)).min(rem);
            let zeros = (word.trailing_zeros() as usize).min(avail);
            if zeros > 0 {
                c0 += zeros;
                step += zeros;
            } else {
                c0 += 1;
                step += 1;
                rank1 += 1;
                st = 1;
            }
        } else {
            let word = s1[c1 >> 6] >> (c1 & 63);
            let avail = (64 - (c1 & 63)).min(rem);
            let ones = ((!word).trailing_zeros() as usize).min(avail);
            if ones > 0 {
                c1 += ones;
                step += ones;
                rank1 += ones;
            } else {
                c1 += 1;
                step += 1;
                st = 0;
            }
        }
    }
    let bit = if st == 0 {
        ((s0[c0 >> 6] >> (c0 & 63)) & 1) != 0
    } else {
        ((s1[c1 >> 6] >> (c1 & 63)) & 1) != 0
    };

    (n_right, bit, rank1)
}

fn ra_block_o1_fast(
    tree: &WtTreeV3,
    n: usize,
    row: usize,
    src: &[u8],
    pos: &mut usize,
) -> (u8, usize, usize, usize) {
    let WtNodeFast::Internal { left, right } = tree.nodes[usize::from(tree.root)] else {
        return match tree.nodes[usize::from(tree.root)] {
            WtNodeFast::Leaf(sym) => (sym, 0, 0, 0),
            _ => (0, 0, 0, 0),
        };
    };

    let (n_right, bit, rank1) = o1_root_bit_and_rank1(n, row, src, pos);
    let children_pos = *pos;
    let n_left = n - n_right;

    let sym = if bit {
        if !matches!(tree.nodes[usize::from(left)], WtNodeFast::Leaf(_)) {
            skip_subtree_o0_fast(&tree.nodes, left, n_left, src, pos);
        }
        ra_subtree_o0_fast(&tree.nodes, right, n_right, rank1, src, pos)
    } else {
        ra_subtree_o0_fast(&tree.nodes, left, n_left, row - rank1, src, pos)
    };
    (sym, children_pos, n_right, rank1)
}

// ============================================================================
// Public Byte Container: PivcoPpBytes
// ============================================================================

/// Compressed byte stream encoded with PIVCO++ v3.
///
/// Supports full-block decoding ([`decode`](Self::decode),
/// [`decode_into`](Self::decode_into)), bounded-work point random access
/// ([`get`](Self::get): `O(depth)` on `Raw`/`Flat` nodes and `O(block)` worst-case
/// on Gray RRR-15 / Order-1 `ctx1` roots), and eagerly-validated `O(n)` wire
/// serialization ([`to_bytes`](Self::to_bytes), [`from_bytes`](Self::from_bytes)).
#[derive(Clone)]
pub struct PivcoPpBytes {
    len: usize,
    rrr_variant_id: u8,
    tree: WtTreeV3,
    block_offsets: Vec<usize>,
    payload: Vec<u8>,
    order1_blocks: usize,
    order0_blocks: usize,
}

impl PivcoPpBytes {
    /// Returns the number of decoded bytes in this stream.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the stream contains zero bytes.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the number of blocks encoded with Order-0 root bitmaps.
    #[inline]
    #[must_use]
    pub const fn order0_blocks(&self) -> usize {
        self.order0_blocks
    }

    /// Returns the number of blocks encoded with Order-1 (`ctx1`) root bitmaps.
    #[inline]
    #[must_use]
    pub const fn order1_blocks(&self) -> usize {
        self.order1_blocks
    }

    /// Serializes this encoded stream into the self-contained `PV3B` wire format.
    ///
    /// Returns an error if the decoded length, any block offset, or the payload
    /// length exceeds `u32::MAX`.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let len_u32 = u32::try_from(self.len)
            .map_err(|_| pivco_err!("PIVCO++ v3 stream length {} exceeds u32::MAX", self.len))?;
        let is_leaf = matches!(
            self.tree.nodes[usize::from(self.tree.root)],
            WtNodeFast::Leaf(_)
        );
        let payload_len_u32 = if is_leaf {
            0u32
        } else {
            u32::try_from(self.payload.len()).map_err(|_| {
                pivco_err!(
                    "PIVCO++ v3 payload length {} exceeds u32::MAX",
                    self.payload.len()
                )
            })?
        };
        let est = 14
            + self.tree.active_syms.len() * 2
            + if is_leaf {
                0
            } else {
                self.block_offsets.len() * 4 + self.payload.len()
            };
        let mut out = Vec::with_capacity(est);
        out.extend_from_slice(MAGIC_BYTES);
        out.push(WIRE_VERSION);
        out.push(self.rrr_variant_id);
        out.extend_from_slice(&len_u32.to_le_bytes());
        if self.len == 0 {
            return Ok(out);
        }
        self.tree.write_to(&mut out);
        if is_leaf {
            return Ok(out);
        }
        for &off in &self.block_offsets {
            let off_u32 = u32::try_from(off)
                .map_err(|_| pivco_err!("PIVCO++ v3 block offset {off} exceeds u32::MAX"))?;
            out.extend_from_slice(&off_u32.to_le_bytes());
        }
        out.extend_from_slice(&payload_len_u32.to_le_bytes());
        out.extend_from_slice(&self.payload);
        Ok(out)
    }

    /// Parses and eagerly validates (`O(n)`) a `PV3B` wire buffer.
    ///
    /// All headers, stream length bounds (`<= MAX_STREAM_LEN`), Huffman Kraft
    /// invariants, block offsets, RRR-15 class/offset bounds, and Order-1 lane
    /// cursor invariants are verified up-front so subsequent
    /// [`decode_into`](Self::decode_into) and [`get`](Self::get) calls are
    /// guaranteed memory-safe and panic-free.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        if buf.len() < 10 {
            return Err(pivco_err!("truncated PIVCO++ v3 bytes header"));
        }
        if &buf[0..4] != MAGIC_BYTES {
            return Err(pivco_err!("invalid PIVCO++ v3 bytes magic"));
        }
        if buf[4] != WIRE_VERSION {
            return Err(pivco_err!("unsupported PIVCO++ v3 wire version"));
        }
        let rrr_variant_id = buf[5];
        if rrr_variant_id != RRR_VARIANT_ID_DUAL15 {
            return Err(pivco_err!("unsupported RRR variant ID: {rrr_variant_id}"));
        }
        let mut pos = 6usize;
        let len = read_u32_checked(buf, &mut pos)? as usize;
        if len > MAX_STREAM_LEN {
            return Err(pivco_err!(
                "PIVCO++ v3 stream length {len} exceeds MAX_STREAM_LEN ({MAX_STREAM_LEN})"
            ));
        }
        if len == 0 {
            if pos != buf.len() {
                return Err(pivco_err!(
                    "trailing bytes in empty PIVCO++ v3 bytes stream"
                ));
            }
            return Ok(Self {
                len: 0,
                rrr_variant_id,
                tree: WtTreeV3::single_leaf(0),
                block_offsets: Vec::new(),
                payload: Vec::new(),
                order1_blocks: 0,
                order0_blocks: 0,
            });
        }

        let tree = WtTreeV3::read_from(buf, &mut pos)?;
        let num_blocks = len.div_ceil(BLOCK_LEN);
        if matches!(tree.nodes[usize::from(tree.root)], WtNodeFast::Leaf(_)) {
            if pos != buf.len() {
                return Err(pivco_err!(
                    "trailing bytes in single-leaf PIVCO++ v3 bytes stream"
                ));
            }
            return Ok(Self {
                len,
                rrr_variant_id,
                tree,
                block_offsets: Vec::new(),
                payload: Vec::new(),
                order1_blocks: 0,
                order0_blocks: num_blocks,
            });
        }

        let offsets_bytes = num_blocks
            .checked_mul(4)
            .ok_or_else(|| pivco_err!("block_offsets overflow"))?;
        let header_end = pos
            .checked_add(offsets_bytes)
            .and_then(|p| p.checked_add(4))
            .ok_or_else(|| pivco_err!("block_offsets header overflow"))?;
        if header_end > buf.len() {
            return Err(pivco_err!("truncated block_offsets"));
        }
        let mut block_offsets = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            block_offsets.push(read_u32_checked(buf, &mut pos)? as usize);
        }
        let payload_len = read_u32_checked(buf, &mut pos)? as usize;
        let payload_end = pos
            .checked_add(payload_len)
            .ok_or_else(|| pivco_err!("payload_len overflow"))?;
        if payload_end != buf.len() {
            return Err(pivco_err!("payload_len mismatch or trailing bytes"));
        }
        let payload = buf[pos..payload_end].to_vec();

        let mut ws = PpDecodeWorkspace::new();
        let mut order1_blocks = 0usize;
        let mut order0_blocks = 0usize;
        for b in 0..num_blocks {
            let off = block_offsets[b];
            let next_off = if b + 1 < num_blocks {
                block_offsets[b + 1]
            } else {
                payload.len()
            };
            if off > next_off || next_off > payload.len() {
                return Err(pivco_err!("invalid block_offsets ordering or bounds"));
            }
            let blk_slice = &payload[off..next_off];
            if blk_slice.is_empty() {
                return Err(pivco_err!("empty block slice"));
            }
            let start = b * BLOCK_LEN;
            let n = (len - start).min(BLOCK_LEN);
            let mode = blk_slice[0];
            let mut bpos = 1usize;
            match mode {
                0 => {
                    validate_subtree_o0_checked(&tree.nodes, tree.root, n, blk_slice, &mut bpos)?;
                    order0_blocks += 1;
                }
                1 => {
                    validate_block_o1_checked(&tree, n, blk_slice, &mut bpos, &mut ws)?;
                    order1_blocks += 1;
                }
                _ => return Err(pivco_err!("invalid block mode: {mode}")),
            }
            if bpos != blk_slice.len() {
                return Err(pivco_err!("trailing bytes in block payload"));
            }
        }

        Ok(Self {
            len,
            rrr_variant_id,
            tree,
            block_offsets,
            payload,
            order1_blocks,
            order0_blocks,
        })
    }

    /// Decodes the entire byte stream into a newly allocated `Vec<u8>`.
    #[must_use]
    pub fn decode(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.len];
        let mut ws = PpDecodeWorkspace::new();
        let _ = self.decode_into_with_workspace(&mut out, &mut ws);
        out
    }

    /// Decodes the entire byte stream into `out[..self.len()]`.
    pub fn decode_into(&self, out: &mut [u8]) -> Result<()> {
        let mut ws = PpDecodeWorkspace::new();
        self.decode_into_with_workspace(out, &mut ws)
    }

    /// Decodes the entire byte stream into `out` (which must have length `self.len()`).
    pub fn decode_into_with_workspace(
        &self,
        out: &mut [u8],
        ws: &mut PpDecodeWorkspace,
    ) -> Result<()> {
        if out.len() != self.len {
            return Err(pivco_err!(
                "decode output buffer length mismatch: got {}, expected {}",
                out.len(),
                self.len
            ));
        }
        if self.len == 0 {
            return Ok(());
        }
        if let WtNodeFast::Leaf(sym) = self.tree.nodes[usize::from(self.tree.root)] {
            out.fill(sym);
            return Ok(());
        }
        for (b, &off) in self.block_offsets.iter().enumerate() {
            let start = b * BLOCK_LEN;
            let n = (self.len - start).min(BLOCK_LEN);
            let mut pos = off;
            let mode = self.payload[pos];
            pos += 1;
            if mode == 0 {
                decode_subtree_o0_fast(
                    &self.tree.nodes,
                    self.tree.root,
                    n,
                    0,
                    &self.payload,
                    &mut pos,
                    &mut out[start..start + n],
                    ws,
                );
            } else {
                decode_block_o1_fast(
                    &self.tree,
                    n,
                    &self.payload,
                    &mut pos,
                    &mut out[start..start + n],
                    ws,
                );
            }
        }
        Ok(())
    }

    /// Decodes a single byte at `row` without decompressing the full block.
    #[inline]
    pub fn get(&self, row: usize) -> Result<u8> {
        if row >= self.len {
            return Err(pivco_err!("row {row} out of bounds for len {}", self.len));
        }
        if let WtNodeFast::Leaf(sym) = self.tree.nodes[usize::from(self.tree.root)] {
            return Ok(sym);
        }
        let b = row / BLOCK_LEN;
        let in_b = row % BLOCK_LEN;
        let start = b * BLOCK_LEN;
        let n = (self.len - start).min(BLOCK_LEN);
        let mut pos = self.block_offsets[b];
        let mode = self.payload[pos];
        pos += 1;
        let sym = if mode == 0 {
            ra_subtree_o0_fast(
                &self.tree.nodes,
                self.tree.root,
                n,
                in_b,
                &self.payload,
                &mut pos,
            )
        } else {
            ra_block_o1_fast(&self.tree, n, in_b, &self.payload, &mut pos).0
        };
        Ok(sym)
    }
}

/// Encodes `input` bytes using the default [`PivcoPpConfig`].
#[must_use]
pub fn encode_bytes(input: &[u8]) -> PivcoPpBytes {
    let mut ws = PpEncodeWorkspace::new();
    encode_bytes_with_workspace(input, PivcoPpConfig::default(), &mut ws)
}

/// Encodes `input` bytes using an explicit [`PivcoPpConfig`].
#[must_use]
pub fn encode_bytes_with_config(input: &[u8], config: PivcoPpConfig) -> PivcoPpBytes {
    let mut ws = PpEncodeWorkspace::new();
    encode_bytes_with_workspace(input, config, &mut ws)
}

/// Encodes `input` bytes using an explicit [`PivcoPpConfig`] and reusable workspace.
#[must_use]
pub fn encode_bytes_with_workspace(
    input: &[u8],
    config: PivcoPpConfig,
    ws: &mut PpEncodeWorkspace,
) -> PivcoPpBytes {
    let len = input.len();
    if len == 0 {
        return PivcoPpBytes {
            len: 0,
            rrr_variant_id: RRR_VARIANT_ID_DUAL15,
            tree: WtTreeV3::single_leaf(0),
            block_offsets: Vec::new(),
            payload: Vec::new(),
            order1_blocks: 0,
            order0_blocks: 0,
        };
    }
    let hist = histogram_u8_4way(input);
    let tree = WtTreeV3::from_hist(&hist);
    let num_blocks = len.div_ceil(BLOCK_LEN);
    if matches!(tree.nodes[usize::from(tree.root)], WtNodeFast::Leaf(_)) {
        return PivcoPpBytes {
            len,
            rrr_variant_id: RRR_VARIANT_ID_DUAL15,
            tree,
            block_offsets: Vec::new(),
            payload: Vec::new(),
            order1_blocks: 0,
            order0_blocks: num_blocks,
        };
    }

    let mut block_offsets = Vec::with_capacity(num_blocks);
    let mut payload = Vec::with_capacity(len);
    let mut order1_blocks = 0usize;
    let mut order0_blocks = 0usize;

    for b in 0..num_blocks {
        block_offsets.push(payload.len());
        let start = b * BLOCK_LEN;
        let end = (start + BLOCK_LEN).min(len);
        let blk = &input[start..end];
        if encode_block_v3(&tree, blk, config, &mut payload, ws) {
            order1_blocks += 1;
        } else {
            order0_blocks += 1;
        }
    }

    PivcoPpBytes {
        len,
        rrr_variant_id: RRR_VARIANT_ID_DUAL15,
        tree,
        block_offsets,
        payload,
        order1_blocks,
        order0_blocks,
    }
}

/// Decodes a [`PivcoPpBytes`] container into a newly allocated `Vec<u8>`.
#[must_use]
pub fn decode_bytes(encoded: &PivcoPpBytes) -> Vec<u8> {
    encoded.decode()
}

/// Decodes a [`PivcoPpBytes`] container into `out[..encoded.len()]`.
pub fn decode_bytes_into(encoded: &PivcoPpBytes, out: &mut [u8]) -> Result<()> {
    encoded.decode_into(out)
}

// ============================================================================
// Public u32 Container: PivcoPpU32
// ============================================================================

/// Compressed `u32` stream encoded with PIVCO++ v3 (`Pow2-Bin` symbols in a
/// [`PivcoPpBytes`] wavelet tree plus per-block packed low extra bits, or
/// direct `u8` fast path when all values fit in `0..=255`).
#[derive(Clone)]
pub struct PivcoPpU32 {
    len: usize,
    direct_u8: bool,
    syms: PivcoPpBytes,
    raw_block_offsets: Vec<usize>,
    raw_bits: Vec<u8>,
    raw_bits_wire_len: usize,
}

#[inline]
fn read_le_u64_at(data: &[u8], byte_pos: usize) -> u64 {
    u64::from_le_bytes([
        data[byte_pos],
        data[byte_pos + 1],
        data[byte_pos + 2],
        data[byte_pos + 3],
        data[byte_pos + 4],
        data[byte_pos + 5],
        data[byte_pos + 6],
        data[byte_pos + 7],
    ])
}

#[inline]
fn read_raw_extra(raw_slice: &[u8], bit_off: usize, ebits: u32) -> u32 {
    let byte_off = bit_off >> 3;
    if byte_off >= raw_slice.len() {
        return 0;
    }
    let shift = bit_off & 7;
    let mut raw = [0u8; 8];
    let avail = (raw_slice.len() - byte_off).min(8);
    raw[..avail].copy_from_slice(&raw_slice[byte_off..byte_off + avail]);
    ((u64::from_le_bytes(raw) >> shift) & ((1u64 << ebits) - 1)) as u32
}

#[inline]
fn unpack_pow2_block_u32(syms: &[u8], raw: &[u8], out: &mut [u32]) {
    let n = syms.len();
    let raw_len = raw.len();
    let mut bit_pos = 0usize;
    let mut i = 0usize;

    // SAFETY: `i + 2 <= n <= out.len()` and `byte_pos + 8 <= raw_len` is checked before
    // `read_le_u64_at`.
    unsafe {
        while i + 2 <= n {
            let byte_pos = bit_pos >> 3;
            if byte_pos + 8 > raw_len {
                break;
            }
            let p0 = *POW2_LUT.get_unchecked(usize::from(*syms.get_unchecked(i)));
            let p1 = *POW2_LUT.get_unchecked(usize::from(*syms.get_unchecked(i + 1)));
            let e0 = usize::from(p0.ebits);
            let e1 = usize::from(p1.ebits);
            if e0 + e1 <= 56 {
                let word = read_le_u64_at(raw, byte_pos) >> (bit_pos & 7);
                *out.get_unchecked_mut(i) = p0.base + ((word as u32) & p0.mask);
                *out.get_unchecked_mut(i + 1) = p1.base + (((word >> e0) as u32) & p1.mask);
                bit_pos += e0 + e1;
                i += 2;
                continue;
            }
            let w0 = read_le_u64_at(raw, byte_pos) >> (bit_pos & 7);
            *out.get_unchecked_mut(i) = p0.base + ((w0 as u32) & p0.mask);
            bit_pos += e0;
            i += 1;
        }
    }
    while i < n {
        let info = POW2_LUT[usize::from(syms[i])];
        let eb = usize::from(info.ebits);
        let extra = if eb == 0 {
            0u32
        } else {
            let val = read_raw_extra(raw, bit_pos, u32::from(info.ebits));
            bit_pos += eb;
            val
        };
        out[i] = info.base + extra;
        i += 1;
    }
}

impl PivcoPpU32 {
    /// Returns the number of decoded `u32` values in this stream.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the stream contains zero values.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns `true` if all values fit in `u8` and were stored without extra-bit splitting.
    #[inline]
    #[must_use]
    pub const fn is_direct_u8(&self) -> bool {
        self.direct_u8
    }

    /// Returns the number of symbol blocks encoded with Order-0 root bitmaps.
    #[inline]
    #[must_use]
    pub const fn order0_blocks(&self) -> usize {
        self.syms.order0_blocks()
    }

    /// Returns the number of symbol blocks encoded with Order-1 (`ctx1`) root bitmaps.
    #[inline]
    #[must_use]
    pub const fn order1_blocks(&self) -> usize {
        self.syms.order1_blocks()
    }

    /// Serializes this encoded `u32` stream into the self-contained `PV3I` wire format.
    ///
    /// Returns an error if the decoded length, embedded symbol stream length,
    /// any raw-bit block offset, or `raw_bits` length exceeds `u32::MAX`.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let len_u32 = u32::try_from(self.len)
            .map_err(|_| pivco_err!("PIVCO++ v3 ints length {} exceeds u32::MAX", self.len))?;
        let syms_wire = self.syms.to_bytes()?;
        let syms_wire_len_u32 = u32::try_from(syms_wire.len()).map_err(|_| {
            pivco_err!(
                "PIVCO++ v3 ints syms wire length {} exceeds u32::MAX",
                syms_wire.len()
            )
        })?;
        let raw_bits_len_u32 = if self.direct_u8 || self.len == 0 {
            0u32
        } else {
            u32::try_from(self.raw_bits_wire_len).map_err(|_| {
                pivco_err!(
                    "PIVCO++ v3 ints raw_bits length {} exceeds u32::MAX",
                    self.raw_bits_wire_len
                )
            })?
        };
        let raw_extra = if self.direct_u8 || self.len == 0 {
            0
        } else {
            self.raw_block_offsets.len() * 4 + 4 + self.raw_bits_wire_len
        };
        let mut out = Vec::with_capacity(14 + syms_wire.len() + raw_extra);
        out.extend_from_slice(MAGIC_INTS);
        out.push(WIRE_VERSION);
        out.push(u8::from(self.direct_u8));
        out.extend_from_slice(&len_u32.to_le_bytes());
        out.extend_from_slice(&syms_wire_len_u32.to_le_bytes());
        out.extend_from_slice(&syms_wire);
        if !self.direct_u8 && self.len > 0 {
            for &off in &self.raw_block_offsets {
                let off_u32 = u32::try_from(off).map_err(|_| {
                    pivco_err!("PIVCO++ v3 ints raw block offset {off} exceeds u32::MAX")
                })?;
                out.extend_from_slice(&off_u32.to_le_bytes());
            }
            out.extend_from_slice(&raw_bits_len_u32.to_le_bytes());
            out.extend_from_slice(&self.raw_bits[..self.raw_bits_wire_len]);
        }
        Ok(out)
    }

    /// Parses and eagerly validates (`O(n)`) a `PV3I` wire buffer, including
    /// exact per-block `raw_bits` byte-span verification against the decoded
    /// `Pow2-Bin` symbols.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        if buf.len() < 14 {
            return Err(pivco_err!("truncated PIVCO++ v3 ints header"));
        }
        if &buf[0..4] != MAGIC_INTS {
            return Err(pivco_err!("invalid PIVCO++ v3 ints magic"));
        }
        if buf[4] != WIRE_VERSION {
            return Err(pivco_err!("unsupported PIVCO++ v3 ints version"));
        }
        let flags = buf[5];
        if flags > 1 {
            return Err(pivco_err!("invalid PIVCO++ v3 ints flags: {flags}"));
        }
        let direct_u8 = flags == 1;
        let mut pos = 6usize;
        let len = read_u32_checked(buf, &mut pos)? as usize;
        if len > MAX_STREAM_LEN {
            return Err(pivco_err!(
                "PIVCO++ v3 ints length {len} exceeds MAX_STREAM_LEN ({MAX_STREAM_LEN})"
            ));
        }
        let syms_wire_len = read_u32_checked(buf, &mut pos)? as usize;
        let syms_end = pos
            .checked_add(syms_wire_len)
            .ok_or_else(|| pivco_err!("syms_wire_len overflow"))?;
        if syms_end > buf.len() {
            return Err(pivco_err!("truncated syms wire in PIVCO++ v3 ints"));
        }
        let syms = PivcoPpBytes::from_bytes(&buf[pos..syms_end])?;
        pos = syms_end;
        if syms.len != len {
            return Err(pivco_err!("syms.len != ints.len"));
        }

        if direct_u8 || len == 0 {
            if pos != buf.len() {
                return Err(pivco_err!(
                    "trailing bytes in direct_u8/empty PIVCO++ v3 ints"
                ));
            }
            return Ok(Self {
                len,
                direct_u8,
                syms,
                raw_block_offsets: Vec::new(),
                raw_bits: Vec::new(),
                raw_bits_wire_len: 0,
            });
        }

        for &(sym, _) in &syms.tree.active_syms {
            if sym >= 128 {
                return Err(pivco_err!("invalid pow2 symbol >= 128: {sym}"));
            }
        }

        let num_blocks = len.div_ceil(BLOCK_LEN);
        let offsets_bytes = num_blocks
            .checked_mul(4)
            .ok_or_else(|| pivco_err!("raw_block_offsets overflow"))?;
        let offsets_end = pos
            .checked_add(offsets_bytes)
            .and_then(|p| p.checked_add(4))
            .ok_or_else(|| pivco_err!("raw_block_offsets header overflow"))?;
        if offsets_end > buf.len() {
            return Err(pivco_err!("truncated raw_block_offsets"));
        }
        let mut raw_block_offsets = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            raw_block_offsets.push(read_u32_checked(buf, &mut pos)? as usize);
        }
        let raw_bits_wire_len = read_u32_checked(buf, &mut pos)? as usize;
        let raw_bits_end = pos
            .checked_add(raw_bits_wire_len)
            .ok_or_else(|| pivco_err!("raw_bits_len overflow"))?;
        if raw_bits_end != buf.len() {
            return Err(pivco_err!("raw_bits_len mismatch or trailing bytes"));
        }

        let mut ws = PpDecodeWorkspace::new();
        let mut blk_syms = [0u8; BLOCK_LEN];
        for b in 0..num_blocks {
            let off = raw_block_offsets[b];
            let next = if b + 1 < num_blocks {
                raw_block_offsets[b + 1]
            } else {
                raw_bits_wire_len
            };
            if off > next || next > raw_bits_wire_len {
                return Err(pivco_err!("invalid raw_block_offsets ordering or bounds"));
            }
            let start = b * BLOCK_LEN;
            let n = (len - start).min(BLOCK_LEN);
            let req_bits: usize =
                if let WtNodeFast::Leaf(sym) = syms.tree.nodes[usize::from(syms.tree.root)] {
                    n * usize::from(POW2_LUT[usize::from(sym)].ebits)
                } else {
                    let mut spos = syms.block_offsets[b];
                    let mode = syms.payload[spos];
                    spos += 1;
                    if mode == 0 {
                        decode_subtree_o0_fast(
                            &syms.tree.nodes,
                            syms.tree.root,
                            n,
                            0,
                            &syms.payload,
                            &mut spos,
                            &mut blk_syms[..n],
                            &mut ws,
                        );
                    } else {
                        decode_block_o1_fast(
                            &syms.tree,
                            n,
                            &syms.payload,
                            &mut spos,
                            &mut blk_syms[..n],
                            &mut ws,
                        );
                    }
                    blk_syms[..n]
                        .iter()
                        .map(|&s| usize::from(POW2_LUT[usize::from(s)].ebits))
                        .sum()
                };
            let req_bytes = req_bits.div_ceil(8);
            let block_span = next - off;
            if block_span != req_bytes {
                return Err(pivco_err!(
                    "PV3I block {b} raw_bits length mismatch: got {block_span}, need {req_bytes}"
                ));
            }
        }

        let mut raw_bits = Vec::with_capacity(raw_bits_wire_len + 8);
        raw_bits.extend_from_slice(&buf[pos..raw_bits_end]);
        raw_bits.extend_from_slice(&[0u8; 8]);

        Ok(Self {
            len,
            direct_u8,
            syms,
            raw_block_offsets,
            raw_bits,
            raw_bits_wire_len,
        })
    }

    /// Decodes the entire `u32` stream into a newly allocated `Vec<u32>`.
    #[must_use]
    pub fn decode(&self) -> Vec<u32> {
        let mut out = vec![0u32; self.len];
        let mut ws = PpDecodeWorkspace::new();
        let _ = self.decode_into_with_workspace(&mut out, &mut ws);
        out
    }

    /// Decodes the entire `u32` stream into `out[..self.len()]`.
    pub fn decode_into(&self, out: &mut [u32]) -> Result<()> {
        let mut ws = PpDecodeWorkspace::new();
        self.decode_into_with_workspace(out, &mut ws)
    }

    /// Decodes the entire `u32` stream into `out` (which must have length `self.len()`).
    pub fn decode_into_with_workspace(
        &self,
        out: &mut [u32],
        ws: &mut PpDecodeWorkspace,
    ) -> Result<()> {
        if out.len() != self.len {
            return Err(pivco_err!(
                "decode output buffer length mismatch: got {}, expected {}",
                out.len(),
                self.len
            ));
        }
        if self.len == 0 {
            return Ok(());
        }
        let num_blocks = self.len.div_ceil(BLOCK_LEN);
        let mut blk_syms = [0u8; BLOCK_LEN];
        if let WtNodeFast::Leaf(sym) = self.syms.tree.nodes[usize::from(self.syms.tree.root)] {
            if self.direct_u8 {
                out.fill(u32::from(sym));
                return Ok(());
            }
            blk_syms.fill(sym);
            for b in 0..num_blocks {
                let start = b * BLOCK_LEN;
                let n = (self.len - start).min(BLOCK_LEN);
                let raw_off = self.raw_block_offsets[b];
                let raw_next = if b + 1 < num_blocks {
                    self.raw_block_offsets[b + 1]
                } else {
                    self.raw_bits_wire_len
                };
                unpack_pow2_block_u32(
                    &blk_syms[..n],
                    &self.raw_bits[raw_off..raw_next],
                    &mut out[start..start + n],
                );
            }
            return Ok(());
        }

        for (b, &off) in self.syms.block_offsets.iter().enumerate() {
            let start = b * BLOCK_LEN;
            let n = (self.len - start).min(BLOCK_LEN);
            let mut pos = off;
            let mode = self.syms.payload[pos];
            pos += 1;
            if mode == 0 {
                decode_subtree_o0_fast(
                    &self.syms.tree.nodes,
                    self.syms.tree.root,
                    n,
                    0,
                    &self.syms.payload,
                    &mut pos,
                    &mut blk_syms[..n],
                    ws,
                );
            } else {
                decode_block_o1_fast(
                    &self.syms.tree,
                    n,
                    &self.syms.payload,
                    &mut pos,
                    &mut blk_syms[..n],
                    ws,
                );
            }
            if self.direct_u8 {
                widen_u8_to_u32(&blk_syms[..n], &mut out[start..start + n]);
            } else {
                let raw_off = self.raw_block_offsets[b];
                let raw_next = if b + 1 < num_blocks {
                    self.raw_block_offsets[b + 1]
                } else {
                    self.raw_bits_wire_len
                };
                unpack_pow2_block_u32(
                    &blk_syms[..n],
                    &self.raw_bits[raw_off..raw_next],
                    &mut out[start..start + n],
                );
            }
        }
        Ok(())
    }

    /// Decodes a single `u32` value at `row` without decompressing the full block.
    pub fn get(&self, row: usize) -> Result<u32> {
        if row >= self.len {
            return Err(pivco_err!("row {row} out of bounds for len {}", self.len));
        }
        if self.direct_u8 {
            return self.syms.get(row).map(u32::from);
        }

        let num_blocks = self.len.div_ceil(BLOCK_LEN);
        let b = row / BLOCK_LEN;
        let in_b = row % BLOCK_LEN;
        let raw_off = self.raw_block_offsets[b];
        let raw_next = if b + 1 < num_blocks {
            self.raw_block_offsets[b + 1]
        } else {
            self.raw_bits_wire_len
        };
        let raw_slice = &self.raw_bits[raw_off..raw_next];

        if let WtNodeFast::Leaf(sym) = self.syms.tree.nodes[usize::from(self.syms.tree.root)] {
            let info = POW2_LUT[usize::from(sym)];
            if info.ebits == 0 {
                return Ok(info.base);
            }
            let bit_off = in_b * usize::from(info.ebits);
            return Ok(info.base + read_raw_extra(raw_slice, bit_off, u32::from(info.ebits)));
        }

        let start = b * BLOCK_LEN;
        let n = (self.len - start).min(BLOCK_LEN);
        let blk_pos = self.syms.block_offsets[b];
        let mode = self.syms.payload[blk_pos];
        let mut pos = blk_pos + 1;

        if mode == 0 {
            let sym = ra_subtree_o0_fast(
                &self.syms.tree.nodes,
                self.syms.tree.root,
                n,
                in_b,
                &self.syms.payload,
                &mut pos,
            );
            let info = POW2_LUT[usize::from(sym)];
            if info.ebits == 0 {
                return Ok(info.base);
            }
            let mut p2 = blk_pos + 1;
            let bit_off = prefix_ebits_o0_fast(
                &self.syms.tree.nodes,
                &self.syms.tree.uniform_ebits,
                self.syms.tree.root,
                n,
                in_b,
                &self.syms.payload,
                &mut p2,
            );
            return Ok(info.base + read_raw_extra(raw_slice, bit_off, u32::from(info.ebits)));
        }

        let (sym, children_pos, n_right, p_right) =
            ra_block_o1_fast(&self.syms.tree, n, in_b, &self.syms.payload, &mut pos);
        let info = POW2_LUT[usize::from(sym)];
        if info.ebits == 0 {
            return Ok(info.base);
        }

        if let Some(u_eb) = self.syms.tree.uniform_ebits[usize::from(self.syms.tree.root)] {
            let bit_off = in_b * usize::from(u_eb);
            return Ok(info.base + read_raw_extra(raw_slice, bit_off, u32::from(info.ebits)));
        }

        let WtNodeFast::Internal { left, right } =
            self.syms.tree.nodes[usize::from(self.syms.tree.root)]
        else {
            return Ok(info.base);
        };
        let n_left = n - n_right;
        let p_left = in_b - p_right;
        let mut cp = children_pos;
        let mut bit_off = 0usize;
        if p_left > 0 {
            if let Some(eb) = self.syms.tree.uniform_ebits[usize::from(left)] {
                bit_off += p_left * usize::from(eb);
                if p_right > 0 && self.syms.tree.uniform_ebits[usize::from(right)].is_none() {
                    skip_subtree_o0_fast(
                        &self.syms.tree.nodes,
                        left,
                        n_left,
                        &self.syms.payload,
                        &mut cp,
                    );
                }
            } else {
                let save = cp;
                bit_off += prefix_ebits_o0_fast(
                    &self.syms.tree.nodes,
                    &self.syms.tree.uniform_ebits,
                    left,
                    n_left,
                    p_left,
                    &self.syms.payload,
                    &mut cp,
                );
                if p_right > 0 && self.syms.tree.uniform_ebits[usize::from(right)].is_none() {
                    cp = save;
                    skip_subtree_o0_fast(
                        &self.syms.tree.nodes,
                        left,
                        n_left,
                        &self.syms.payload,
                        &mut cp,
                    );
                }
            }
        } else if p_right > 0 && self.syms.tree.uniform_ebits[usize::from(right)].is_none() {
            skip_subtree_o0_fast(
                &self.syms.tree.nodes,
                left,
                n_left,
                &self.syms.payload,
                &mut cp,
            );
        }
        if p_right > 0 {
            if let Some(eb) = self.syms.tree.uniform_ebits[usize::from(right)] {
                bit_off += p_right * usize::from(eb);
            } else {
                bit_off += prefix_ebits_o0_fast(
                    &self.syms.tree.nodes,
                    &self.syms.tree.uniform_ebits,
                    right,
                    n_right,
                    p_right,
                    &self.syms.payload,
                    &mut cp,
                );
            }
        }
        Ok(info.base + read_raw_extra(raw_slice, bit_off, u32::from(info.ebits)))
    }
}

/// Encodes `input` `u32` values using the default [`PivcoPpConfig`].
#[must_use]
pub fn encode_u32(input: &[u32]) -> PivcoPpU32 {
    let mut ws = PpEncodeWorkspace::new();
    encode_u32_with_workspace(input, PivcoPpConfig::default(), &mut ws)
}

/// Encodes `input` `u32` values using an explicit [`PivcoPpConfig`].
#[must_use]
pub fn encode_u32_with_config(input: &[u32], config: PivcoPpConfig) -> PivcoPpU32 {
    let mut ws = PpEncodeWorkspace::new();
    encode_u32_with_workspace(input, config, &mut ws)
}

/// Encodes `input` `u32` values using an explicit [`PivcoPpConfig`] and reusable workspace.
#[must_use]
pub fn encode_u32_with_workspace(
    input: &[u32],
    config: PivcoPpConfig,
    ws: &mut PpEncodeWorkspace,
) -> PivcoPpU32 {
    let len = input.len();
    if len == 0 {
        return PivcoPpU32 {
            len: 0,
            direct_u8: true,
            syms: encode_bytes_with_workspace(&[], config, ws),
            raw_block_offsets: Vec::new(),
            raw_bits: Vec::new(),
            raw_bits_wire_len: 0,
        };
    }
    let mut or_all = 0u32;
    for &v in input {
        or_all |= v;
    }
    if or_all <= 255 {
        let mut sym_vec = Vec::with_capacity(len);
        for &v in input {
            sym_vec.push(v as u8);
        }
        let syms = encode_bytes_with_workspace(&sym_vec, config, ws);
        return PivcoPpU32 {
            len,
            direct_u8: true,
            syms,
            raw_block_offsets: Vec::new(),
            raw_bits: Vec::new(),
            raw_bits_wire_len: 0,
        };
    }

    let mut sym_vec = Vec::with_capacity(len);
    let num_blocks = len.div_ceil(BLOCK_LEN);
    let mut raw_block_offsets = Vec::with_capacity(num_blocks);
    let mut raw_bits = Vec::with_capacity(len * 2 + 8);

    for b in 0..num_blocks {
        raw_block_offsets.push(raw_bits.len());
        let start = b * BLOCK_LEN;
        let end = (start + BLOCK_LEN).min(len);
        let mut bw = BitWriter64::new(&mut raw_bits);
        for &v in &input[start..end] {
            let (sym, extra, ebits) = pow2_encode_u32(v);
            sym_vec.push(sym);
            if ebits > 0 {
                bw.write(u64::from(extra), ebits);
            }
        }
        bw.flush();
    }

    let raw_bits_wire_len = raw_bits.len();
    raw_bits.extend_from_slice(&[0u8; 8]);
    let syms = encode_bytes_with_workspace(&sym_vec, config, ws);
    PivcoPpU32 {
        len,
        direct_u8: false,
        syms,
        raw_block_offsets,
        raw_bits,
        raw_bits_wire_len,
    }
}

/// Decodes a [`PivcoPpU32`] container into a newly allocated `Vec<u32>`.
#[must_use]
pub fn decode_u32(encoded: &PivcoPpU32) -> Vec<u32> {
    encoded.decode()
}

/// Decodes a [`PivcoPpU32`] container into `out[..encoded.len()]`.
pub fn decode_u32_into(encoded: &PivcoPpU32, out: &mut [u32]) -> Result<()> {
    encoded.decode_into(out)
}
