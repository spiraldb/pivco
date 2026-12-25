// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
#pragma once

// Skewed blocks, where a split sends most values to a single symbol: chains of such splits,
// and roots with one rare subtree.
// Each block in either queue owns at least MIN_ROWS output bytes. Use these
// whole-block kernels only for batches large enough to populate the GPU.
namespace skew {
constexpr unsigned MIN_ROWS = 8192;
constexpr unsigned MAX_RARE = 4096;
constexpr unsigned MAX_DEPTH = 11;
constexpr unsigned INVERT = 1u << 24;
constexpr unsigned RAW = 1u << 25;

struct Chain {
    uint2 path[MAX_DEPTH];
    unsigned depth, last, out, n;
};

// A chain emits a literal on one side of every split. Normalize the other
// side to a one bit, so every thread follows the same list of descriptors.
static bool plan_chain(const Node* nodes, unsigned ref, unsigned out, Chain& chain) {
    chain.depth = 0;
    chain.out = out;
    chain.n = nodes[ref].n;
    while (!(ref & LEAF) && chain.depth < MAX_DEPTH) {
        const Node& node = nodes[ref];
        if (!node.n || node.kind < 16 || node.kind >= 64 ||
            !((node.left | node.right) & LEAF)) return false;
        const bool raw = node.kind == 16 && (node.left & node.right & LEAF);
        const bool invert = !(node.left & LEAF);
        const unsigned symbol = uint8_t(invert ? node.right : node.left);
        const unsigned meta = (node.n - 1) | (symbol << 16) |
                              (invert ? INVERT : 0) | (raw ? RAW : 0);
        chain.path[chain.depth++] = make_uint2(raw ? node.src : node.rank, meta);
        ref = invert ? node.left : node.right;
    }
    chain.last = uint8_t(ref);
    return (ref & LEAF) && chain.depth >= 4;
}

static bool rare_branch(const Node& node, const Node* nodes) {
    if (!((node.left ^ node.right) & LEAF)) return false;
    const Node& child = nodes[node.left & LEAF ? node.right : node.left];
    return child.n && child.n <= MAX_RARE && child.n <= node.n / 8;
}

// As in merge8, compute the eight exclusive ranks in nibbles. Only the
// continuing child needs a permutation because the other child is constant.
__device__ __forceinline__ uint2 insert_leaf(unsigned bits, unsigned leaf, uint2 child) {
    const unsigned mask = route_mask(bits);
    const unsigned ranks = mask * 0x11111110u;
    const unsigned a = __byte_perm(child.x, child.y, ranks);
    const unsigned b = __byte_perm(child.x, child.y, ranks >> 16);
    return make_uint2(__byte_perm(leaf, a, 0x3210u | (mask << 2)),
                      __byte_perm(leaf, b, 0x3210u | ((mask >> 16) << 2)));
}

__global__ void decode_chains(const Chain* paths, const uint64_t* __restrict__ ranks,
                              const uint8_t* __restrict__ wire, uint8_t* out, uint32_t* error) {
    if (cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*error).load(cuda::memory_order_relaxed)) return;
    const Chain& chain = paths[blockIdx.x];
    const unsigned depth = chain.depth;
    for (unsigned i = threadIdx.x * 8; i < chain.n; i += 8 * blockDim.x) {
        unsigned pos = i;
        unsigned history[MAX_DEPTH], fill[MAX_DEPTH];
        // Unrolling keeps the routing bytes in registers. An empty window
        // may start at the end of a child, as in gather8.
        #pragma unroll
        for (unsigned j = 0; j < MAX_DEPTH; ++j) {
            if (j >= depth) continue;
            const uint2 v = chain.path[j];
            const unsigned last = v.y & 65535;
            pos = min(pos, last);
            unsigned bits;
            if (v.y & RAW) {
                bits = u16le(wire + v.x + pos / 8) >> (pos & 7);
            } else {
                const unsigned w = pos / 32;
                const auto entry = __ldg(ranks + v.x + w);
                const unsigned hi = unsigned(__ldg(ranks + v.x + min(w + 1, last / 32)));
                bits = __funnelshift_r(unsigned(entry), hi, pos & 31);
                const unsigned before = right_before(entry, pos);
                if (v.y & INVERT) bits = ~bits;
                pos = v.y & INVERT ? pos - before : before;
            }
            history[j] = bits;
            fill[j] = uint8_t(v.y >> 16) * 0x01010101u;
        }
        const unsigned last = chain.last * 0x01010101u;
        uint2 result = make_uint2(last, last);
        #pragma unroll
        for (int j = MAX_DEPTH - 1; j >= 0; --j)
            if (unsigned(j) < depth) result = insert_leaf(history[j], fill[j], result);
        reinterpret_cast<uint2*>(out + chain.out)[i / 8] = result;
    }
}

// Gather only the rare subtree into shared memory. All lanes can then
// expand the common symbol without waiting for occasional deep walks.
__global__ void decode_rare(const uint4* nodes, const Tile* tiles, const uint8_t* wire,
                            const uint8_t* symbols, const uint64_t* ranks,
                            uint8_t* out, uint32_t* error) {
    if (__syncthreads_or(cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*error)
                         .load(cuda::memory_order_relaxed) != 0)) return;
    const Tile tile = tiles[blockIdx.x];
    const uint4 root = nodes[tile.root];
    const bool invert = !(root.y & LEAF);
    const unsigned child = invert ? root.y : root.z;
    const unsigned n = nodes[child].w & 65535;
    const unsigned leaf = uint8_t(invert ? root.z : root.y) * 0x01010101u;
    __shared__ uint32_t words[MAX_RARE / 4 + 4];
    auto* data = reinterpret_cast<uint8_t*>(words);
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x)
        data[i] = walk(nodes, child, i, wire, symbols, ranks, error);
    // A final window can start at n and read three aligned words.
    if (threadIdx.x < 16) data[n + threadIdx.x] = 0;
    __syncthreads();
    for (unsigned i = threadIdx.x * 8; i < tile.n; i += blockDim.x * 8) {
        const auto entry = __ldg(ranks + root.x + i / 32);
        const unsigned bits = unsigned(entry) >> (i & 31);
        const unsigned before = right_before(entry, i);
        const unsigned pos = min(n, invert ? i - before : before);
        const unsigned shift = (pos & 3) * 8;
        const unsigned a = words[pos / 4], b = words[pos / 4 + 1], c = words[pos / 4 + 2];
        const auto window = make_uint2(__funnelshift_r(a, b, shift), __funnelshift_r(b, c, shift));
        reinterpret_cast<uint2*>(out + tile.out)[i / 8] = insert_leaf(invert ? ~bits : bits, leaf, window);
    }
}
} // namespace skew
