// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
#pragma once

// Broad trees, with 16 to 128 descriptors in a block. One thread block copies its block's node
// descriptors and rank words into shared memory, then every thread walks them locally.
namespace broad {
constexpr unsigned MAX_NODES = 128;
// Four levels of ranks for a 32768-row block plus per-node word rounding.
constexpr unsigned MAX_WORDS = 4352;

struct Block {
    unsigned root, out, n;
    unsigned first_node = FULL, end_node = 0;
    unsigned first_word = FULL, end_word = 0;
};

// Resolved constant branches can skip descriptors. Bound the full spans,
// including any gaps, so the kernel can keep direct indexing.
static void include(Block& block, const Node* nodes, unsigned ref) {
    if (ref & LEAF) return;
    block.first_node = std::min(block.first_node, ref);
    block.end_node = std::max(block.end_node, ref + 1);
    const Node& node = nodes[ref];
    if (node.kind < 16 || node.kind >= 64) return;
    if (node.kind == 16 && (node.left & node.right & LEAF)) return;
    block.first_word = std::min(block.first_word, node.rank);
    block.end_word = std::max(block.end_word, node.rank + (node.n + 31) / 32);
    include(block, nodes, node.left);
    include(block, nodes, node.right);
}

static bool plan(Block& block, const Node* nodes, const Tile& tile) {
    block = Block{tile.root, tile.out, nodes[tile.root].n};
    include(block, nodes, tile.root);
    const unsigned span = block.end_node - block.first_node;
    return span >= 16 && span <= MAX_NODES && block.end_word > block.first_word &&
           block.end_word - block.first_word <= MAX_WORDS;
}

__global__ void decode_cached(const uint4* nodes, const Block* blocks, const uint8_t* wire,
                              const uint8_t* symbols, const uint64_t* ranks, uint8_t* out,
                              uint32_t* error) {
    if (__syncthreads_or(cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*error)
                         .load(cuda::memory_order_relaxed) != 0)) return;
    const Block block = blocks[blockIdx.x];
    __shared__ uint4 local[MAX_NODES];
    __shared__ uint64_t words[MAX_WORDS];
    // Only internal rank nodes use local child indices. Raw terminal
    // pairs, flat alphabets and wire offsets keep their global encoding.
    if (threadIdx.x < block.end_node - block.first_node) {
        uint4 node = nodes[block.first_node + threadIdx.x];
        if ((node.w >> 16) == 16) {
            node.x -= block.first_word;
            if (!(node.y & LEAF)) node.y -= block.first_node;
            if (!(node.z & LEAF)) node.z -= block.first_node;
        }
        local[threadIdx.x] = node;
    }
    for (unsigned j = threadIdx.x; j < block.end_word - block.first_word; j += blockDim.x)
        words[j] = ranks[block.first_word + j];
    __syncthreads();
    for (unsigned i = threadIdx.x; i < block.n; i += blockDim.x) {
        out[block.out + i] = walk<true>(local, block.root - block.first_node, i,
                                        wire, symbols, words, error);
    }
}
} // namespace broad
