// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
// SPDX-FileCopyrightText: 2026 Marcin Żukowski
// SPDX-FileComment: Derived from pivco-huffman at commit 16b48fcf at https://github.com/MarcinZukowski/pivco-huffman

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::panic,
    clippy::similar_names,
    clippy::unwrap_used,
    clippy::use_debug
)]

use alloc::vec;

use crate::MAX_SYMS;
use crate::PivcoTree;
use crate::PivcoTreeMode;
use crate::Result;
use crate::encode_pow2_bin;

#[test]
fn test_tree_wire_roundtrip_and_validation() -> Result<()> {
    let mut counts = [0u64; MAX_SYMS];
    for (s, slot) in counts.iter_mut().enumerate().take(64) {
        *slot = ((s + 1) * 17) as u64;
    }
    for mode in [PivcoTreeMode::Huffman, PivcoTreeMode::OrderPreserving] {
        for allow_flat in [false, true] {
            let tree = PivcoTree::build(&counts, mode, allow_flat);
            let bytes = tree.to_bytes();
            let decoded = PivcoTree::from_bytes(&bytes)?;
            assert_eq!(tree.rank_to_sym, decoded.rank_to_sym);
            assert_eq!(tree.is_order_preserving(), decoded.is_order_preserving());
            assert_eq!(bytes, decoded.to_bytes());
        }
    }

    // Invalid wire trees must fail cleanly.
    for bad in [
        vec![],
        vec![0x00],                   // truncated leaf
        vec![0x01, 0x00, 1, 0x00, 1], // duplicate symbol
        vec![0x07],                   // invalid opcode
        vec![0x00, 0, 0x00],          // trailing byte
    ] {
        assert!(
            PivcoTree::from_bytes(&bad).is_err(),
            "expected err for {bad:?}"
        );
    }
    // Bounded Pow2-Bin deserialization rejects symbols >= MAX_SYMS (150), while general
    // byte-alphabet deserialization accepts 0..=255.
    assert!(PivcoTree::from_bytes_bounded(&[0x00, MAX_SYMS as u8], MAX_SYMS).is_err());
    assert_eq!(PivcoTree::from_bytes(&[0x00, 255])?.rank_to_sym(), &[255]);

    // Sanity check `encode_pow2_bin` covers full `u64` range.
    let (sym, ebits, _) = encode_pow2_bin(u64::MAX);
    assert_eq!(sym, (MAX_SYMS - 1) as u8);
    assert_eq!(ebits, 62);
    Ok(())
}
