// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
//! Force a chosen tree even for blocks which would otherwise be raw.
use pivco::{
    ByteEncoder, ByteOptions, BytesView, ContainerHeader, EncodedBytes, FormatFeatures, PivcoTree,
    Result,
};

pub fn encode(input: &[u8], tree: PivcoTree, opts: ByteOptions) -> Result<EncodedBytes> {
    let block_size = if opts.block_size == 0 {
        pivco::DEFAULT_BYTE_BLOCK_SIZE
    } else {
        opts.block_size
    };
    let mut encoder = ByteEncoder::new();
    let (mut headers, mut bodies, mut offsets) = (Vec::new(), Vec::new(), Vec::new());
    if !input.is_empty() {
        offsets.resize(8, 0);
    }
    for block in input.chunks(block_size) {
        encoder.encode_block(&tree, block, opts.pha_enabled, &mut headers, &mut bodies)?;
        offsets.extend_from_slice(&(headers.len() as u32).to_le_bytes());
        offsets.extend_from_slice(&(bodies.len() as u32).to_le_bytes());
    }
    let trees = [tree];
    let view = BytesView::try_new(
        input.len(),
        block_size,
        &trees,
        &[],
        &offsets,
        &headers,
        &bodies,
    )?;
    let tree = trees[0].to_bytes();
    let mut serialized = ContainerHeader {
        version: view.version(),
        features: FormatFeatures::NONE,
        block_size: block_size as u16,
        len: input.len() as u64,
        tree_len: tree.len() as u16,
    }
    .to_bytes()?
    .to_vec();
    serialized.extend_from_slice(&tree);
    if !input.is_empty() {
        serialized.resize(serialized.len().next_multiple_of(4), 0);
    }
    serialized.extend_from_slice(&offsets);
    serialized.extend_from_slice(&bodies);
    serialized.extend_from_slice(&headers);
    EncodedBytes::from_bytes(&serialized)
}
