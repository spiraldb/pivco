// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! `docs/format-v1.html` draws real encoder output. Each figure records the bytes it draws in
//! `data-example` and `data-bytes`; this checks them against the encoder. After a change that
//! alters them, run `python3 scripts/format_diagrams.py` with the new bytes.

use crate::ByteEncoder;
use crate::ByteOptions;
use crate::EncodedBytes;
use crate::PivcoTree;
use crate::Result;
use alloc::string::String;
use alloc::vec::Vec;

const GUIDE: &str = include_str!("../../docs/format-v1.html");

fn hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|b| alloc::format!("{b:02x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The headers, then the body, that `encode_block` writes for `block` under `tree`.
fn spans(tree: &PivcoTree, block: &[u8]) -> Result<Vec<u8>> {
    let (mut headers, mut body) = (Vec::new(), Vec::new());
    ByteEncoder::new().encode_block(tree, block, false, &mut headers, &mut body)?;
    headers.extend_from_slice(&body);
    Ok(headers)
}

/// The headers, then the bodies, of a whole stream.
fn stream_spans(input: &[u8], opts: ByteOptions) -> Result<Vec<u8>> {
    let encoded = EncodedBytes::encode(input, opts)?;
    let mut out = encoded.headers().to_vec();
    out.extend_from_slice(encoded.bodies());
    Ok(out)
}

/// Every `(data-example, data-bytes)` pair in the page.
fn drawn() -> Vec<(&'static str, &'static str)> {
    let mut out = Vec::new();
    let mut rest = GUIDE;
    while let Some(at) = rest.find("data-example=\"") {
        rest = &rest[at + "data-example=\"".len()..];
        let name_end = rest.find('"').unwrap();
        let name = &rest[..name_end];
        rest = &rest[name_end..];
        let bytes_at = rest.find("data-bytes=\"").unwrap() + "data-bytes=\"".len();
        rest = &rest[bytes_at..];
        let bytes_end = rest.find('"').unwrap();
        out.push((name, &rest[..bytes_end]));
        rest = &rest[bytes_end..];
    }
    out
}

#[test]
fn format_guide_shows_real_bytes() -> Result<()> {
    // The running example: 16 values whose tree has a leaf, non-leaf nodes and a flat node.
    let run = b"abacabadabaeabaf";
    let tree = ByteEncoder::fit_tree(run, ByteOptions::ph(), false)?;
    let mut three_blocks = run.to_vec();
    three_blocks.extend_from_slice(&[b'a'; 16]);
    three_blocks.extend_from_slice(b"fedc");
    let mut sparse = alloc::vec![b'a'; 128];
    sparse[64] = b'b';
    let every_20th = |n: usize| -> Vec<u8> {
        (0..n)
            .map(|i| if i % 20 == 7 { b'b' } else { b'a' })
            .collect()
    };
    let expected: [(&str, Vec<u8>); 7] = [
        (
            "run",
            crate::compress_bytes(run, ByteOptions::ph().with_block_size(32_768))?,
        ),
        (
            "run3",
            EncodedBytes::encode_with_tree(
                &three_blocks,
                tree.clone(),
                ByteOptions::ph().with_block_size(16),
            )?
            .to_bytes()?,
        ),
        ("run-block", spans(&tree, run)?),
        ("zero-block", spans(&tree, &[b'a'; 16])?),
        ("sparse", stream_spans(&sparse, ByteOptions::pha())?),
        (
            "masked",
            stream_spans(&every_20th(2048), ByteOptions::pha())?,
        ),
        ("rans", stream_spans(&every_20th(8192), ByteOptions::pha())?),
    ];
    let drawn = drawn();
    for (name, bytes) in &expected {
        let shown: Vec<_> = drawn.iter().filter(|(n, _)| n == name).collect();
        assert!(!shown.is_empty(), "the guide draws no {name} example");
        for (_, page) in shown {
            assert_eq!(*page, hex(bytes), "{name}: regenerate docs/format-v1.html");
        }
    }
    for (name, _) in &drawn {
        assert!(
            expected.iter().any(|(n, _)| n == name),
            "the guide draws {name}, which this test does not check"
        );
    }
    Ok(())
}
