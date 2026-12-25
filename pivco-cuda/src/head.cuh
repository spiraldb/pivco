// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#pragma once

namespace head {
constexpr unsigned THREADS = 128;

// Reuse the group launch only if every block is an entropy-coded split
// between a literal and a horizontal group or raw pair. Mixing block sizes
// would require a second launch or a variable-length block scan.
static unsigned plan(const Node* nodes, const Tile* groups, unsigned count,
                     const Tile* rare, unsigned nrare, unsigned& bytes) {
    unsigned rows = 0, tail = 0;
    for (unsigned i = 0; i < count + nrare; ++i) {
        const auto& tile = i < count ? groups[i] : rare[i - count];
        const auto& root = nodes[tile.root];
        if ((tile.out & 15) || (root.n != 16384 && root.n != 32768) ||
            (rows && root.n != rows) || root.kind < 32 || root.kind >= 64 ||
            !(root.left & LEAF) || (root.right & LEAF)) return 0;
        const auto& child = nodes[root.right];
        if (!child.n || root.expected_right != child.n ||
            !((child.kind >= 2 && child.kind <= 7) ||
              (child.kind == 16 && (child.left & child.right & LEAF)))) return 0;
        rows = root.n;
        tail = std::max(tail, child.n);
    }
    // Round up for the last unpack, then allow one speculative window.
    bytes = ((tail + 15) / 16 + 1) * sizeof(uint4);
    return rows;
}

// Each lane scans four or eight adjacent words. The block barrier publishes
// the per-warp totals before lanes write their exclusive word offsets.
template<unsigned ROWS>
__device__ __forceinline__ bool scan(const unsigned* bitmap, unsigned* prefix, unsigned expected) {
    constexpr unsigned K = ROWS / (32 * THREADS);
    static_assert(K == 4 || K == 8);
    __shared__ unsigned totals[THREADS / 32];
    const unsigned base = threadIdx.x * K;
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    unsigned offsets[K], sum = 0;
    #pragma unroll
    for (unsigned j = 0; j < K; j += 4) {
        const uint4 bits = reinterpret_cast<const uint4*>(bitmap)[(base + j) / 4];
        offsets[j] = sum;     sum += __popc(bits.x);
        offsets[j + 1] = sum; sum += __popc(bits.y);
        offsets[j + 2] = sum; sum += __popc(bits.z);
        offsets[j + 3] = sum; sum += __popc(bits.w);
    }
    const unsigned count = sum;
    #pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        const unsigned prev = __shfl_up_sync(FULL, sum, delta);
        if (lane >= delta) sum += prev;
    }
    if (lane == 31) totals[warp] = sum;
    __syncthreads();
    unsigned carry = sum - count;
    #pragma unroll
    for (unsigned i = 0; i < THREADS / 32 - 1; ++i)
        if (warp > i) carry += totals[i];
    #pragma unroll
    for (unsigned j = 0; j < K; j += 4)
        reinterpret_cast<uint4*>(prefix)[(base + j) / 4] =
            make_uint4(carry + offsets[j], carry + offsets[j + 1],
                       carry + offsets[j + 2], carry + offsets[j + 3]);
    return threadIdx.x == THREADS - 1 && carry + count != expected;
}

// Warp zero decodes the root's 32 interleaved rANS states. The other
// three warps independently unpack the child into shared memory.
template<unsigned ROWS>
__global__ void decode(const Node* nodes, const uint4* compact, const Tile* tiles,
                       const uint8_t* wire, const uint8_t* symbols, const uint32_t* tables,
                       uint8_t* out, uint32_t* error) {
    const Tile tile = tiles[blockIdx.x];
    const Node root = nodes[tile.root];
    __shared__ __align__(16) uint32_t table[2048];
    __shared__ __align__(16) uint32_t bitmap[ROWS / 32];
    extern __shared__ uint4 data[];
    bool invalid = false;
    if (threadIdx.x < 32) {
        const unsigned lane = threadIdx.x;
        const auto* src = wire + root.src;
        uint32_t state = u32le(src + 4 * lane);
        RansInput<true> reader(src, root.aux, lane);
        invalid = state < (1u << 15);
        const auto* lut = reinterpret_cast<const uint4*>(tables + (root.kind & 15) * 2048);
        #pragma unroll
        for (unsigned i = lane; i < 512; i += 32) reinterpret_cast<uint4*>(table)[i] = lut[i];
        __syncwarp();
        for (unsigned j = 0; j < ROWS / 8; j += 32) {
            const unsigned e = table[state & 2047];
            reinterpret_cast<uint8_t*>(bitmap)[j + lane] = uint8_t(e ^ (root.kind >= 48 ? 255 : 0));
            state = reader.advance(state, e, src, root.aux, lane);
        }
        invalid |= state != (1u << 15) || reader.cursor != root.aux;
    } else {
        // plan() guarantees a raw pair or packed codes, neither needs ranks.
        groups::horizontal(data, __ldg(compact + root.right), wire, symbols, nullptr,
                           threadIdx.x - 32, THREADS - 32);
    }
    if (__syncthreads_or(invalid)) {
        if (!threadIdx.x) fail(error);
        return;
    }
    // Reuse the retired entropy table for local ranks. Reject a wrong
    // population before using any of these ranks as shared offsets.
    auto* prefix = table;
    const bool mismatch = scan<ROWS>(bitmap, prefix, root.expected_right);
    if (__syncthreads_or(mismatch)) {
        if (!threadIdx.x) fail(error);
        return;
    }
    const unsigned leaf = uint8_t(root.left) * 0x01010101u;
    #pragma unroll 2
    for (unsigned i = threadIdx.x * 16; i < ROWS; i += THREADS * 16) {
        const unsigned word = bitmap[i / 32];
        const unsigned pos = prefix[i / 32] + __popc(word & ((1u << (i & 31)) - 1));
        const unsigned bits = word >> (i & 31);
        const auto a = skew::insert_leaf(bits, leaf, groups::window(data, 0, pos));
        const auto b = skew::insert_leaf(bits >> 8, leaf, groups::window(data, 0, pos + __popc(bits & 255)));
        reinterpret_cast<uint4*>(out + tile.out)[i / 16] = make_uint4(a.x, a.y, b.x, b.y);
    }
}
} // namespace head
