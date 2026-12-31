// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
#pragma once

// Decode one block bottom up. Each of the two levels holds at most one
// block's worth of values. Round each child up to a uint4 and reserve
// another uint4 for speculative loads at the end of the child.
namespace groups {
constexpr unsigned MAX_ROWS = 32768;
constexpr unsigned LEVEL = MAX_ROWS / sizeof(uint4) + 4;
// A deep merge alternates these same buffers without allocating a
// third. With five merge levels, a buffer can hold children of at
// most three ancestor pairs. Allow a rounding word and a guard for
// each of those six children.
constexpr unsigned DEEP_LEVEL = MAX_ROWS / sizeof(uint4) + 12;
constexpr unsigned DEEP_BYTES = 2 * DEEP_LEVEL * sizeof(uint4);
constexpr unsigned SHARED_BYTES = 2 * LEVEL * sizeof(uint4);
// With a single merge the second level can hold the root bitmap and ranks.
constexpr unsigned SINGLE_BYTES = LEVEL * sizeof(uint4) + MAX_ROWS / 32 * sizeof(uint64_t);
constexpr unsigned MAX_TAIL = 12288;

// A terminal pair expands directly in stage(), even with an entropy bitmap.
static bool needs_merge(const Node* nodes, unsigned ref) {
    if (ref & LEAF) return false;
    const Node& node = nodes[ref];
    return node.kind >= 16 && node.kind < 64 && !(node.left & node.right & LEAF);
}

static bool fits(const Node* nodes, unsigned ref, unsigned levels, unsigned& budget) {
    if (ref & LEAF) return true;
    const auto& n = nodes[ref];
    if (!n.n) return false;
    if ((n.kind >= 2 && n.kind <= 8) || (n.kind >= 130 && n.kind <= 135)) return true;
    if (n.kind < 16 || n.kind >= 64) return false;
    if (n.left & n.right & LEAF) return true;
    // Beyond the staged merges, allow a small subtree to be walked once.
    if (!levels) {
        if (n.n > budget) return false;
        budget -= n.n;
        return true;
    }
    return fits(nodes, n.left, levels - 1, budget) &&
           fits(nodes, n.right, levels - 1, budget);
}

// The original shared merge handles two wide levels. Count values
// that would still need scalar walks at the third and fourth levels.
static void count_deep(const Node* nodes, unsigned ref, unsigned depth, size_t& third, size_t& fourth) {
    if (!needs_merge(nodes, ref)) return;
    const auto& node = nodes[ref];
    if (depth == 2) third += node.n;
    if (depth == 3) {
        fourth += node.n;
        return;
    }
    count_deep(nodes, node.left, depth + 1, third, fourth);
    count_deep(nodes, node.right, depth + 1, third, fourth);
}

static bool plan(const Node& root, const Node* nodes, unsigned levels) {
    // Bound total scalar work, so a broad tree with four small
    // grandchildren still uses the rank cache or global traversal.
    unsigned budget = std::min(MAX_TAIL, root.n / 2);
    return root.n <= MAX_ROWS && !(root.left & root.right & LEAF) &&
           fits(nodes, root.left, levels, budget) && fits(nodes, root.right, levels, budget);
}

// Each lane owns one of 64 interleaved streams. All loads of a given
// byte plane are contiguous. The final partial tile is horizontal.
template <unsigned D>
__device__ __forceinline__ void unpack_vertical(uint4* dst, const uint4& node, const uint8_t* wire,
                                                const uint8_t* symbols) {
    constexpr unsigned rows = D == 4 ? 2 : (D == 2 || D == 6 ? 4 : 8);
    for (unsigned i = threadIdx.x; i < node.z / rows; i += blockDim.x) {
        unsigned base = (i / 64) * 64 * rows + (i & 63);
        const uint8_t* p = wire + node.x + (i / 64) * 64 * (rows * D / 8) + (i & 63);
        uint64_t bits = 0;
#pragma unroll
        for (unsigned k = 0; k < rows * D / 8; ++k) bits |= uint64_t(p[64 * k]) << (8 * k);
#pragma unroll
        for (unsigned j = 0; j < rows; ++j)
            reinterpret_cast<uint8_t*>(dst)[base + 64 * j] =
                symbols[node.y + unsigned((bits >> (j * D)) & ((1u << D) - 1))];
    }
}

// A subset of the block may unpack a horizontal group while other warps
// decode an independent bitmap. Vertical groups use this for the tail.
__device__ __forceinline__ void horizontal(uint4* dst, uint4 node, const uint8_t* wire,
                                           const uint8_t* symbols, const uint64_t* ranks,
                                           unsigned lane, unsigned threads) {
    const unsigned n = node.w & 65535, kind = node.w >> 16;
    for (unsigned i = (kind >= 128 ? node.z : 0) + lane * 16; i < n; i += threads * 16) {
        uint4 v;
#define FLAT(D) case D: v = decode_flat16<D>(wire, node.x, i, symbols + node.y); break
        switch (kind & 127) {
            FLAT(2); FLAT(3); FLAT(4); FLAT(5); FLAT(6); FLAT(7); FLAT(8);
        default: {
            // Raw pairs read packed bits directly. Other pairs already have ranks.
            unsigned b = kind == 1 ? u16le(wire + node.x + i / 8)
                                   : unsigned(__ldg(ranks + node.x + i / 32)) >> (i & 31);
            unsigned a = uint8_t(node.y) * 0x01010101u, c = uint8_t(node.z) * 0x01010101u;
            v = make_uint4(expand_binary4(b & 15, a, c), expand_binary4((b >> 4) & 15, a, c),
                           expand_binary4((b >> 8) & 15, a, c), expand_binary4((b >> 12) & 15, a, c));
        }
        }
#undef FLAT
        dst[i / 16] = v;
    }
    if (!lane) dst[(n + 15) / 16] = make_uint4(0, 0, 0, 0);
}

// Return the occupied length in uint4s. Literal children need no space.
// The guarded wire permits one last 16-symbol unpack past the logical end.
__device__ __forceinline__ unsigned stage(uint4* dst, unsigned ref, const uint4* nodes,
                                          const uint8_t* wire, const uint8_t* symbols,
                                          const uint64_t* ranks, uint32_t* error) {
    if (ref & LEAF) return 0;
    const auto node = __ldg(nodes + ref);
    const unsigned n = node.w & 65535;
    const unsigned kind = node.w >> 16;
    if (kind == 16 && !(node.y & node.z & LEAF)) {
        auto* bytes = reinterpret_cast<uint8_t*>(dst);
        for (unsigned i = threadIdx.x; i < n; i += blockDim.x)
            bytes[i] = walk(nodes, ref, i, wire, symbols, ranks, error);
        if (threadIdx.x < 16) bytes[n + threadIdx.x] = 0;
        return (n + 15) / 16 + 1;
    }
    if (kind >= 128) {
#define VERT(D) case 128 + D: unpack_vertical<D>(dst, node, wire, symbols); break
        switch (kind) {
            VERT(2); VERT(3); VERT(4); VERT(5); VERT(6); VERT(7);
        }
#undef VERT
    }
    horizontal(dst, node, wire, symbols, ranks, threadIdx.x, blockDim.x);
    return (n + 15) / 16 + 1;
}

__device__ __forceinline__ uint2 window(uint4* src, unsigned ref, unsigned pos) {
    if (ref & LEAF) {
        const unsigned f = uint8_t(ref) * 0x01010101u;
        return make_uint2(f, f);
    }
    // A child can supply zero output bytes. In that case pos may equal
    // its length. The extra uint4 covers all three aligned word loads.
    const unsigned* p = reinterpret_cast<unsigned*>(src) + pos / 4;
    return make_uint2(__funnelshift_r(p[0], p[1], (pos & 3) * 8),
                      __funnelshift_r(p[1], p[2], (pos & 3) * 8));
}

// Share a single copy of the unpacker between the deeper merge paths.
__device__ __noinline__ unsigned unpack(uint4* dst, unsigned ref, const uint4* nodes,
                                       const uint8_t* wire, const uint8_t* symbols,
                                       const uint64_t* ranks, uint32_t* error) {
    return stage(dst, ref, nodes, wire, symbols, ranks, error);
}

template <bool FLAT = false>
__device__ __forceinline__ void merge_children(uint4* dst, uint4* tmp, uint4 node,
                                                unsigned off, const uint64_t* ranks) {
    const unsigned n = node.w & 65535;
    for (unsigned i = threadIdx.x * 8; i < n; i += blockDim.x * 8) {
        const auto e = __ldg(ranks + node.x + i / 32);
        unsigned p = right_before(e, i);
        reinterpret_cast<uint2*>(dst)[i / 8] =
            merge8(unsigned(e) >> (i & 31), window(tmp, FLAT ? 0 : node.y, i - p),
                   window(tmp + off, FLAT ? 0 : node.z, p));
    }
    if (threadIdx.x < 16) reinterpret_cast<uint8_t*>(dst)[((n + 7) & ~7) + threadIdx.x] = 0;
}

// For horizontal frequency groups, the common symbols and the two
// less frequent groups can all unpack before the first barrier.
// Whole-block tiles start at position zero. Reuse pos for the width
// of the first group, or leave it zero for the general merge.
static unsigned parallel_width(const Node& root, const Node* nodes) {
    if ((root.left & LEAF) || !needs_merge(nodes, root.right)) return 0;
    const Node& right = nodes[root.right];
    if ((right.left | right.right) & LEAF) return 0;
    // The fixed warp split assumes a dominant head and a small tail.
    if (right.n > root.n / 2 || nodes[right.right].n > root.n / 16) return 0;
    const unsigned width = nodes[root.left].kind;
    if (nodes[right.left].kind != 6 || nodes[right.right].kind != 7) return 0;
    return (width == 4 || width == 5) ? width : 0;
}

template <unsigned D>
__device__ __forceinline__ void stripe(uint4* dst, uint4 node, const uint8_t* wire,
                                       const uint8_t* symbols, unsigned lane, unsigned threads) {
    const unsigned n = node.w & 65535;
    for (unsigned i = lane * 16; i < n; i += threads * 16)
        dst[i / 16] = decode_flat16<D>(wire, node.x, i, symbols + node.y);
    if (!lane) dst[(n + 15) / 16] = make_uint4(0, 0, 0, 0);
}

constexpr unsigned NESTED_THREADS = 512;

// Five levels of entropy-coded splits favor fewer spills on GH200.
// All-raw trees favor the extra warps. The two-level parallel unpacker
// always relies on all sixteen warps.
constexpr unsigned DEEP_THREADS = 384;

__device__ __forceinline__ unsigned parallel_groups(uint4* data, const uint4* nodes, uint4 root,
                                                    unsigned width, const uint8_t* wire,
                                                    const uint8_t* symbols, const uint64_t* ranks) {
    const auto left = __ldg(nodes + root.y);
    const auto right = __ldg(nodes + root.z);
    const auto rl = __ldg(nodes + right.y);
    const auto rr = __ldg(nodes + right.z);
    const unsigned off = ((left.w & 65535) + 15) / 16 + 1;
    const unsigned sub = ((rl.w & 65535) + 15) / 16 + 1;
    uint4* tmp = data + LEVEL;
    // Give the largest group twelve warps, the next three and the tail one.
    constexpr unsigned first = 12 * 32, second = 15 * 32;
    const unsigned lane = threadIdx.x;
    if (lane < first) {
        if (width == 4) stripe<4>(data, left, wire, symbols, lane, first);
        else stripe<5>(data, left, wire, symbols, lane, first);
    } else if (lane < second) {
        stripe<6>(tmp, rl, wire, symbols, lane - first, second - first);
    } else {
        stripe<7>(tmp + sub, rr, wire, symbols, lane - second, NESTED_THREADS - second);
    }
    __syncthreads();
    merge_children<true>(data + off, tmp, right, sub, ranks);
    return off;
}

template <unsigned D, bool DEEP>
__device__ __forceinline__ unsigned subtree(uint4* dst, uint4* tmp, unsigned ref, const uint4* nodes,
                                            const uint8_t* wire, const uint8_t* symbols,
                                            const uint64_t* ranks, uint32_t* error) {
    if (ref & LEAF) return 0;
    const auto node = __ldg(nodes + ref);
    const unsigned n = node.w & 65535;
    if ((node.w >> 16) != 16 || (node.y & node.z & LEAF)) {
        if constexpr (DEEP) return unpack(dst, ref, nodes, wire, symbols, ranks, error);
        return stage(dst, ref, nodes, wire, symbols, ranks, error);
    }
    unsigned off;
    if constexpr (D > 1) {
        // Alternate the same two buffers down the tree. The parent
        // destination is free scratch until both children are staged.
        off = subtree<D - 1, DEEP>(tmp, dst, node.y, nodes, wire, symbols, ranks, error);
        subtree<D - 1, DEEP>(tmp + off, dst, node.z, nodes, wire, symbols, ranks, error);
    } else if constexpr (DEEP) {
        off = unpack(tmp, node.y, nodes, wire, symbols, ranks, error);
        unpack(tmp + off, node.z, nodes, wire, symbols, ranks, error);
    } else {
        off = stage(tmp, node.y, nodes, wire, symbols, ranks, error);
        stage(tmp + off, node.z, nodes, wire, symbols, ranks, error);
    }
    __syncthreads();
    merge_children(dst, tmp, node, off, ranks);
    // The sibling may reuse tmp as soon as this function returns.
    __syncthreads();
    return (n + 15) / 16 + 1;
}

template <bool SINGLE, unsigned D, bool LITERAL = false>
__device__ __forceinline__ void merge_validated(const uint4* nodes, Tile t, const uint8_t* wire,
                                      const uint8_t* symbols, const uint64_t* ranks, uint8_t* out,
                                      uint32_t* error, const Node* full) {
    const auto root = __ldg(nodes + t.root);
    extern __shared__ uint4 data[];
    unsigned off;
    auto* local = reinterpret_cast<uint64_t*>(data + LEVEL);
    bool raw = false;
    if constexpr (SINGLE) {
        off = stage(data, root.y, nodes, wire, symbols, ranks, error);
        stage(data + off, root.z, nodes, wire, symbols, ranks, error);
        raw = full && full[t.root].kind == 16;
        // The decision is uniform across the block. Publish both children
        // and the scan before any lane addresses them through a rank.
        const bool invalid = raw && scan_raw(full[t.root], wire, local);
        if (__syncthreads_or(invalid)) {
            if (!threadIdx.x) fail(error);
            return;
        }
    } else {
        uint4* tmp = data + (D > 1 ? DEEP_LEVEL : LEVEL);
        if constexpr (LITERAL) {
            off = 0;
            subtree<1, false>(data, tmp, root.z, nodes, wire, symbols, ranks, error);
        } else if (D == 1 && t.pos) {
            off = parallel_groups(data, nodes, root, t.pos, wire, symbols, ranks);
        } else {
            off = subtree<D, (D > 1)>(data, tmp, root.y, nodes, wire, symbols, ranks, error);
            subtree<D, (D > 1)>(data + off, tmp, root.z, nodes, wire, symbols, ranks, error);
        }
        __syncthreads();
    }
    const auto gather = [&](unsigned i, unsigned p, unsigned bits) {
        if constexpr (LITERAL) {
            const auto fill = uint8_t(root.y) * 0x01010101u;
            return skew::insert_leaf(bits, fill, window(data, 0, p));
        }
        return merge8(bits, window(data, root.y, i - p), window(data + off, root.z, p));
    };
    // Share the root rank between two 8-byte gathers and combine their stores.
    // Deeper merges keep the narrower loop to limit register pressure.
    if constexpr (D == 1) {
        if (((t.n | t.out) & 15) == 0) {
            for (unsigned i = threadIdx.x * 16; i < t.n; i += blockDim.x * 16) {
                const auto entry = raw ? local[i / 32] : __ldg(ranks + root.x + i / 32);
                const unsigned p = right_before(entry, i);
                const unsigned bits = unsigned(entry) >> (i & 31);
                const auto a = gather(i, p, bits);
                const auto b = gather(i + 8, p + __popc(bits & 255), bits >> 8);
                reinterpret_cast<uint4*>(out + t.out)[i / 16] = make_uint4(a.x, a.y, b.x, b.y);
            }
            return;
        }
    }
    for (unsigned i = threadIdx.x * 8; i < t.n; i += blockDim.x * 8) {
        const auto entry = raw ? local[i / 32] : __ldg(ranks + root.x + i / 32);
        reinterpret_cast<uint2*>(out + t.out)[i / 8] =
            gather(i, right_before(entry, i), unsigned(entry) >> (i & 31));
    }
}

template <bool SINGLE, unsigned D, bool LITERAL = false>
__device__ __forceinline__ void merge(const uint4* nodes, const Tile* tiles, const uint8_t* wire,
                                      const uint8_t* symbols, const uint64_t* ranks, uint8_t* out,
                                      uint32_t* error, const Node* full) {
    // Preparation validates populations before they become shared offsets.
    if (__syncthreads_or(cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*error).load(
                             cuda::memory_order_relaxed) != 0))
        return;
    merge_validated<SINGLE, D, LITERAL>(nodes, tiles[blockIdx.x], wire, symbols, ranks, out,
                                           error, full);
}

template <bool SINGLE, unsigned D = 1>
__global__ void decode(const uint4* nodes, const Tile* tiles, const uint8_t* wire,
                       const uint8_t* symbols, const uint64_t* ranks, uint8_t* out, uint32_t* error,
                       const Node* full) {
    merge<SINGLE, D>(nodes, tiles, wire, symbols, ranks, out, error, full);
}

// Keep three blocks resident on sm_90 for the two-level parallel
// unpacker and the five-level merge. Other paths keep their own limits.
template <unsigned D, unsigned THREADS = NESTED_THREADS, bool LITERAL = false>
__global__ __launch_bounds__(THREADS, 3)
void nested(const uint4* nodes, const Tile* tiles, const uint8_t* wire,
          const uint8_t* symbols, const uint64_t* ranks, uint8_t* out, uint32_t* error,
          const Node* full) {
    merge<false, D, LITERAL>(nodes, tiles, wire, symbols, ranks, out, error, full);
}

static auto nested_kernel(unsigned levels, bool all_raw, bool literal) {
    if (literal) return nested<1, NESTED_THREADS, true>;
    if (levels == 4 && !all_raw) return nested<4, DEEP_THREADS>;
    return levels == 4 ? nested<4> : levels == 2 ? decode<false, 2> : nested<1>;
}

static unsigned nested_bytes(unsigned levels) {
    return levels > 1 ? DEEP_BYTES : SHARED_BYTES;
}
} // namespace groups
