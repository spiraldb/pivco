// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

#include <cuda_runtime.h>
#include <cuda/atomic>

#include <cstdint>
#include <cstring>
#include <algorithm>
#include <new>
#include <memory>

#include "timing.cuh"

struct Node {
    uint32_t kind, n, src, aux, left, right, rank, expected_right;
};
struct Tile { uint32_t root, pos, out, n; };
static_assert(sizeof(Node) == 32 && sizeof(Tile) == 16, "Rust/CUDA ABI");
constexpr uint32_t LEAF = 1u << 31;
constexpr uint32_t FULL = 0xffffffffu;

__device__ uint32_t u16le(const uint8_t* p) { return p[0] | uint32_t(p[1]) << 8; }
__device__ uint32_t u32le(const uint8_t* p) {
    return p[0] | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
__device__ void fail(uint32_t* error) { atomicExch(error, 1u); }

constexpr unsigned BITMAP_WARPS = 4;
__host__ __device__ static uint4 native_node(const Node& node);
#include "../../gpu-support/plan.h"

template<unsigned THREADS>
__device__ __forceinline__ unsigned block_exclusive_sum(unsigned count) {
    static_assert(THREADS % 32 == 0);
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    unsigned sum = count;
    #pragma unroll
    for (unsigned offset = 1; offset < 32; offset *= 2) {
        const unsigned prev = __shfl_up_sync(FULL, sum, offset);
        if (lane >= offset) sum += prev;
    }
    __shared__ unsigned totals[THREADS / 32];
    if (lane == 31) totals[warp] = sum;
    __syncthreads();
    unsigned carry = sum - count;
    #pragma unroll
    for (unsigned i = 0; i < THREADS / 32 - 1; ++i)
        if (warp > i) carry += totals[i];
    return carry;
}

// One 256-thread block scans up to 32768 bits. The final thread reports
// a population mismatch. Callers must reject it before using any ranks.
__device__ __forceinline__ bool scan_raw(Node node, const uint8_t* wire, uint64_t* ranks) {
    const uint32_t nw = (node.n + 31) / 32;
    const unsigned w = threadIdx.x * 4;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(wire + node.src);
    const uint32_t* src = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
    uint32_t values[4], local[4], scan = 0;
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const uint32_t i = w + j;
        uint32_t bits = 0;
        if (i < nw) {
            // The second aligned load can extend into the 16-byte wire guard.
            bits = __funnelshift_r(src[i], src[i + 1], (addr & 3) * 8);
            if (i + 1 == nw && (node.n & 31)) bits &= (1u << (node.n & 31)) - 1;
        }
        values[j] = bits;
        local[j] = scan;
        scan += __popc(bits);
    }
    const uint32_t count = scan;
    const unsigned carry = block_exclusive_sum<256>(count);
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j)
        if (w + j < nw)
            ranks[w + j] = uint64_t(values[j]) | (uint64_t(carry + local[j]) << 32);
    return threadIdx.x == 255 && node.expected_right != FULL && carry + count != node.expected_right;
}

__global__ void prepare_raw(const Node* nodes, const uint32_t* jobs,
                           const uint8_t* wire, uint64_t* ranks, uint32_t* error) {
    const Node node = nodes[jobs[blockIdx.x]];
    if (scan_raw(node, wire, ranks + node.rank)) fail(error);
}

// Each warp holds the current aligned 128-byte window and prefetches
// the next one. A round consumes at most 64 bytes, so the cursor can
// cross only one window boundary. Refill after issuing the shuffle
// to keep the next load off the current state's dependency chain.
template<bool PREFETCH>
struct RansInput {
    uint32_t cursor = 128, ready = 128, word = 0, ahead = 0;

    __device__ __forceinline__ static uint32_t load(const uint8_t* src, uint32_t len,
                                                    unsigned base, unsigned lane) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(src) + base;
        const uint32_t* p = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
        // The second aligned load can extend into the 16-byte wire guard.
        return base + 4 * lane < len
            ? __funnelshift_r(p[lane], p[lane + 1], (addr & 3) * 8) : 0;
    }

    __device__ __forceinline__ RansInput(const uint8_t* src, uint32_t len, unsigned lane) {
        // Small batches are latency limited. Large batches save registers
        // by refilling on demand and sharing a block-wide decode table.
        if constexpr (PREFETCH) {
            word = load(src, len, 128, lane);
            ahead = load(src, len, 256, lane);
            ready = 256;
        }
    }

    __device__ __forceinline__ uint32_t advance(uint32_t state, uint32_t entry,
                                                const uint8_t* src, uint32_t len, unsigned lane) {
        state = (entry >> 19) * (state >> 11) + ((entry >> 8) & 2047);
        const uint32_t mask = __ballot_sync(FULL, state < (1u << 15));
        const uint32_t consumed = 2 * __popc(mask);
        if constexpr (!PREFETCH) {
            if (cursor + consumed > ready) {
                ready = cursor + 128;
                word = load(src, len, cursor, lane);
            }
        }
        // A round reads at most half a window. Lanes whose entire word
        // has been consumed can supply the next window in the same shuffle.
        const uint32_t offset = PREFETCH ? (cursor & 127) : (cursor + 128 - ready);
        const uint32_t index = offset / 2 + __popc(mask & ((1u << lane) - 1));
        const uint32_t active = PREFETCH && 4 * lane < (cursor & 124) ? ahead : word;
        const uint32_t pair = __shfl_sync(FULL, active, (index >> 1) & 31);
        // Append the selected 16-bit word below the low half of state.
        const uint32_t next = __byte_perm(state, pair, (index & 1) ? 0x1076u : 0x1054u);
        // The final state and exact cursor checks reject truncated streams.
        cursor += consumed;
        if (PREFETCH && cursor >= ready) {
            word = ahead;
            ready += 128;
            ahead = load(src, len, ready, lane);
        }
        return state < (1u << 15) ? next : state;
    }
};

constexpr unsigned BITMAP_BUCKETS = 4 * 16 + 1;

// Each warp owns a separate table. This also works for small, unsorted batches.
__device__ __forceinline__ const uint32_t* cache_table(const uint32_t* table, unsigned lane) {
    __shared__ __align__(16) uint32_t cache[BITMAP_WARPS][2048];
    uint32_t* lookup = cache[threadIdx.x / 32];
    auto* tile = reinterpret_cast<uint4*>(lookup);
    const auto* src = reinterpret_cast<const uint4*>(table);
    #pragma unroll
    for (unsigned i = lane; i < 512; i += 32) tile[i] = src[i];
    __syncwarp();
    return lookup;
}

// One warp per bitmap: all lanes follow the same entropy stream. Renormalization offsets
// are a ballot + popcount, exactly matching the wire's 32 interleaved rANS states.
enum class TableCache { None, Warp, Block };
template<TableCache CACHE>
__device__ __forceinline__ void prepare_node(Node node, uint lane,
        const uint8_t* wire, const uint32_t* tables, uint64_t* packed_ranks,
        uint32_t* error, uint32_t* shared_table) {
    const uint8_t* src = wire + node.src;
    __shared__ uint32_t temporary[BITMAP_WARPS * 1024];
    uint32_t* dst = temporary + (threadIdx.x / 32) * 1024;
    const uint32_t nw = (node.n + 31) / 32;
    const uint32_t nb = (node.n + 7) / 8;
    if (node.kind == 16) {
        for (uint32_t w = lane; w < nw; w += 32) {
            uint32_t value = 0;
            #pragma unroll
            for (uint32_t b = 0; b < 4; ++b)
                if (4 * w + b < nb) value |= uint32_t(src[4 * w + b]) << (8 * b);
            dst[w] = value;
        }
    } else if (node.kind == 17 || node.kind == 18) {
        for (uint32_t w = lane; w < nw; w += 32) dst[w] = 0;
        __syncwarp();
        for (uint32_t i = lane; i < node.aux; i += 32) {
            const uint32_t pos = u16le(src + 2 * i);
            if (pos >= node.n || (i && pos <= u16le(src + 2 * (i - 1)))) {
                fail(error);
            } else {
                atomicOr(dst + pos / 32, 1u << (pos & 31));
            }
        }
        __syncwarp();
        if (node.kind == 18)
            for (uint32_t w = lane; w < nw; w += 32) dst[w] = ~dst[w];
    } else {
        uint32_t state = u32le(src + 4 * lane);
        if (__any_sync(FULL, state < (1u << 15))) { fail(error); return; }
        RansInput<CACHE == TableCache::Warp> input(src, node.aux, lane);
        const uint32_t* table = tables + (node.kind & 15) * 2048;
        if constexpr (CACHE == TableCache::Warp) table = cache_table(table, lane);
        if constexpr (CACHE == TableCache::Block) table = shared_table;
        auto* bytes = reinterpret_cast<uint8_t*>(dst);
        // Store complete stripes, including the last partial one. Each
        // warp owns 4096 bytes and the scan masks the last logical word.
        for (uint32_t base = 0; base < nb; base += 32) {
            const uint32_t entry = table[state & 2047];
            bytes[base + lane] = uint8_t(entry ^ (node.kind >= 48 ? 255u : 0u));
            state = input.advance(state, entry, src, node.aux, lane);
        }
        if (__any_sync(FULL, state != (1u << 15)) || input.cursor != node.aux) fail(error);
    }
    __syncwarp();
    uint32_t carry = 0;
    for (uint32_t base = 0; base < nw; base += 32) {
        const uint32_t w = base + lane;
        uint32_t value = w < nw ? dst[w] : 0;
        if (w + 1 == nw && (node.n & 31)) value &= (1u << (node.n & 31)) - 1;
        const uint32_t count = __popc(value);
        uint32_t scan = count;
        #pragma unroll
        for (int offset = 1; offset < 32; offset *= 2) {
            asm volatile("{.reg .u32 t; .reg .pred p; shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff; "
                         "@p add.u32 %0, t, %0;}" : "+r"(scan) : "r"(offset));
        }
        if (w < nw) {
            packed_ranks[node.rank + w] = uint64_t(value) | (uint64_t(carry + scan - count) << 32);
        }
        carry += __shfl_sync(FULL, scan, 31);
    }
    if (lane == 0 && node.expected_right != FULL && carry != node.expected_right) fail(error);
}

template<TableCache CACHE, bool dense = false>
__global__ void prepare(const Node* nodes, const uint32_t* jobs, uint32_t njobs,
                        const uint8_t* wire, const uint32_t* tables,
                        uint64_t* packed_ranks, uint32_t* error) {
    const uint32_t job = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    // The first job of each block is real. Padding warps participate
    // in loading the table before they exit at the block barrier.
    __shared__ __align__(16) uint32_t shared_table[CACHE == TableCache::Block ? 2048 : 1];
    if constexpr (CACHE == TableCache::Block) {
        const uint32_t kind = nodes[jobs[blockIdx.x * (blockDim.x / 32)]].kind;
        if (kind >= 32) {
            const uint32_t cached = kind & 15;
            auto* tile = reinterpret_cast<uint4*>(shared_table);
            const auto* src = reinterpret_cast<const uint4*>(tables + cached * 2048);
            #pragma unroll
            for (unsigned i = threadIdx.x; i < 512; i += BITMAP_WARPS * 32) tile[i] = src[i];
        }
        __syncthreads();
    }
    if (job >= njobs) return;
    const uint32_t index = dense ? job : jobs[job];
    if constexpr (dense) {
        if (nodes[index].rank == FULL) return;
    } else if constexpr (CACHE == TableCache::Block) {
        if (index == FULL) return;
    }
    const uint32_t lane = threadIdx.x & 31;
    const Node node = nodes[index];
    prepare_node<CACHE>(node, lane, wire, tables, packed_ranks, error, shared_table);
}

// One warp owns a block with at most one split. The root is the only
// possible bitmap job, so preparation need not wait for another warp.
__global__ void plan_prepare(const uint8_t* wire, Node* nodes, Tile* runs,
        uint* error, const uint* shapes, const PlanRun* plans, uint run_count,
        uint count, const uint* tables, uint64_t* ranks, uint4* compact) {
    const uint i = blockIdx.x * BITMAP_WARPS + threadIdx.x / 32;
    if (i >= count) return;
    const uint lane = threadIdx.x % 32;
    const PlanBlock b = expand_block(wire, plans, run_count, count, i);
    if (!__all_sync(FULL, lane || plan_block(b, wire, shapes, nodes, runs + i))) {
        if (!lane) fail(error);
        return;
    }
    compact_block(b, nodes, compact, lane);
    if (nodes[b.base].rank != FULL)
        prepare_node<TableCache::Warp>(nodes[b.base], lane, wire, tables, ranks, error, nullptr);
}
__device__ __forceinline__ bool step(const Node* nodes, const uint8_t* wire,
                                   const uint8_t* symbols, const uint64_t* ranks, uint32_t& ref,
                                   uint32_t& pos, uint8_t& value, uint32_t* error) {
    if (ref & LEAF) { value = uint8_t(ref); return true; }
    const Node node = nodes[ref];
    // Also prevents corrupt populations from indexing another node's arena.
    if (pos >= node.n) { fail(error); value = 0; return true; }
    if (node.kind == 0) { value = uint8_t(node.left); return true; }
    if (node.kind == 9) { value = wire[node.src + pos]; return true; }
    if (node.kind >= 128) {
        const uint32_t d = node.kind - 128;
        const uint32_t rows = d == 4 ? 2 : (d == 2 || d == 6 ? 4 : 8);
        const uint32_t tile = 64 * rows, begin = pos / tile * tile;
        uint32_t byte, shift, stride;
        if (begin + tile <= node.n) {
            const uint32_t bit = (pos % tile / 64) * d;
            byte = begin * d / 8 + bit / 8 * 64 + pos % 64;
            shift = bit & 7; stride = 64;
        } else { byte = pos * d / 8; shift = (pos * d) & 7; stride = 1; }
        uint32_t code = wire[node.src + byte] >> shift;
        if (shift + d > 8) code |= uint32_t(wire[node.src + byte + stride]) << (8 - shift);
        value = symbols[node.aux + (code & ((1u << d) - 1))];
        return true;
    }
    if (node.kind < 16) {
        const uint32_t bit = pos * node.kind;
        const uint8_t* p = wire + node.src + bit / 8;
        uint32_t code = p[0];
        if ((bit & 7) + node.kind > 8) code |= uint32_t(p[1]) << 8;
        code = (code >> (bit & 7)) & ((1u << node.kind) - 1);
        value = symbols[node.aux + code];
        return true;
    }
    if (node.kind == 64) { ref = node.left; return false; }
    if (node.kind == 16 && (node.left & node.right & LEAF)) {
        const uint32_t bit = (wire[node.src + pos / 8] >> (pos & 7)) & 1;
        value = uint8_t(bit ? node.right : node.left);
        return true;
    }
    const uint32_t w = node.rank + pos / 32;
    const uint64_t entry = ranks[w];
    const uint32_t bitmap = uint32_t(entry);
    const uint32_t bit = (bitmap >> (pos & 31)) & 1;
    const uint32_t before = uint32_t(entry >> 32) + __popc(bitmap & ((1u << (pos & 31)) - 1));
    pos = bit ? before : pos - before;
    ref = bit ? node.right : node.left;
    return false;
}


__global__ void decode(const Node* nodes, const Tile* tiles, const uint8_t* wire,
                       const uint8_t* symbols, const uint64_t* ranks, uint8_t* out,
                       uint32_t* error) {
    if (cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*error).load(cuda::memory_order_relaxed)) return;
    const Tile tile = tiles[blockIdx.x];
    for (unsigned i = threadIdx.x; i < tile.n; i += blockDim.x) {
        uint32_t ref = tile.root, pos = tile.pos + i;
        uint8_t value = 0;
        while (!step(nodes, wire, symbols, ranks, ref, pos, value, error)) {}
        out[tile.out + i] = value;
    }
}

// ---- Stage 2, specialized: building blocks -----------------------------------------------

// The specialized kernels read a 16-byte form of each Node, built by either planner:
//   x = rank offset (splits) or wire offset, y/z = children (or alphabet offset and the end
//   of the vertical tiles), w = n | kind << 16, with kind folded to 0 fill, 1 raw symbol
//   pair, 16 any other split, 9 raw block, or the flat depth (plus 128 if vertical).
// Native plans use one aligned load per node. Keep the population in the
// descriptor so a bad rank can never index a neighboring node's data.
__host__ __device__ static uint4 native_node(const Node& node) {
    const uint32_t kind = node.kind;
    if (kind == 16 && (node.left & node.right & LEAF))
        return make_uint4(node.src, node.left, node.right, node.n | (1u << 16));
    if (kind >= 16 && kind < 128)
        return make_uint4(node.rank, node.left, node.right, node.n | (16u << 16));
    uint32_t vertical_end = 0;
    if (kind >= 128) {
        const uint32_t d = kind - 128;
        const uint32_t rows = d == 4 ? 2 : (d == 2 || d == 6 ? 4 : 8);
        vertical_end = node.n & ~(64 * rows - 1);
    }
    return make_uint4(node.src, kind ? node.aux : node.left, vertical_end, node.n | (kind << 16));
}

// Decode four small-alphabet symbols with register byte permutations.
// Byte loads keep this valid for any alphabet alignment.
template<unsigned DEPTH>
__device__ __forceinline__ uint32_t small_flat4(uint32_t codes, uint4 alphabet) {
    if constexpr (DEPTH == 2) {
        uint32_t selectors = codes & 255;
        selectors = (selectors | (selectors << 4)) & 0x0f0f;
        selectors = (selectors | (selectors << 2)) & 0x3333;
        return __byte_perm(alphabet.x, alphabet.x, selectors);
    } else if constexpr (DEPTH == 3) {
        uint32_t selectors = (codes & 63) | ((codes & 4032) << 2);
        selectors = (selectors & 0x0707) | ((selectors & 0x3838) << 1);
        return __byte_perm(alphabet.x, alphabet.y, selectors);
    } else {
        const uint32_t selectors = codes & 0x7777;
        const uint32_t lo = __byte_perm(alphabet.x, alphabet.y, selectors);
        const uint32_t hi = __byte_perm(alphabet.z, alphabet.w, selectors);
        return __byte_perm(lo, hi, 0x3210 | ((codes >> 1) & 0x4444));
    }
}
template<unsigned DEPTH>
__device__ __forceinline__ uint4 small_alphabet(const uint8_t* alphabet) {
    uint4 result = make_uint4(u32le(alphabet), 0, 0, 0);
    if constexpr (DEPTH >= 3) result.y = u32le(alphabet + 4);
    if constexpr (DEPTH == 4) { result.z = u32le(alphabet + 8); result.w = u32le(alphabet + 12); }
    return result;
}
template<unsigned DEPTH>
__device__ __forceinline__ uint4 decode_flat16(const uint8_t* wire, uint32_t src, uint32_t i,
                                               const uint8_t* alphabet) {
    const uint32_t bit = i * DEPTH;
    const uintptr_t address = reinterpret_cast<uintptr_t>(wire + src + bit / 8);
    const uint32_t shift = (address & 3) * 8 + (bit & 7);
    const uint32_t* p = reinterpret_cast<const uint32_t*>(address & ~uintptr_t(3));
    constexpr unsigned WORDS = (16 * DEPTH + 31) / 32;
    // Packed input and decoded windows are streamed once. Prefer evicting
    // these lines over the descriptors and alphabets reused by other warps.
    uint32_t input[WORDS + 1], stream[WORDS + 1];
    #pragma unroll
    for (unsigned j = 0; j <= WORDS; ++j)
        input[j] = (j == 0 || 16 * DEPTH + shift > 32 * j) ? __ldcs(p + j) : 0;
    #pragma unroll
    for (unsigned j = 0; j < WORDS; ++j)
        stream[j] = __funnelshift_r(input[j], input[j + 1], shift);
    stream[WORDS] = 0;
    if constexpr (DEPTH >= 2 && DEPTH <= 4) {
        const uint4 symbols = small_alphabet<DEPTH>(alphabet);
        uint4 result = make_uint4(0, 0, 0, 0);
        #pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t bit = k * 4 * DEPTH, word = bit / 32, offset = bit & 31;
            const uint32_t codes = offset + 4 * DEPTH > 32
                ? __funnelshift_r(stream[word], stream[word + 1], offset) : stream[word] >> offset;
            const uint32_t value = small_flat4<DEPTH>(codes, symbols);
            if (k == 0) result.x = value;
            else if (k == 1) result.y = value;
            else if (k == 2) result.z = value;
            else result.w = value;
        }
        return result;
    }
    uint4 packed = make_uint4(0, 0, 0, 0);
    #pragma unroll
    for (unsigned k = 0; k < 16; ++k) {
        constexpr uint32_t mask = (1u << DEPTH) - 1;
        const unsigned word = k * DEPTH / 32, offset = k * DEPTH % 32;
        const uint32_t code = offset + DEPTH > 32
            ? __funnelshift_r(stream[word], stream[word + 1], offset)
            : stream[word] >> offset;
        const uint32_t value = uint32_t(alphabet[code & mask]) << (8 * (k & 3));
        if (k < 4) packed.x |= value;
        else if (k < 8) packed.y |= value;
        else if (k < 12) packed.z |= value;
        else packed.w |= value;
    }
    return packed;
}

// Tail loads may consume the zero guard after the body.
__device__ __forceinline__ void store_window(uint8_t* dst, uint4 v, unsigned valid) {
    if (valid == 16 && !(reinterpret_cast<uintptr_t>(dst) & 15)) {
        __stcs(reinterpret_cast<uint4*>(dst), v);
        return;
    }
    #pragma unroll
    for (unsigned k = 0; k < 16; ++k) if (k < valid) {
        const unsigned word = k < 4 ? v.x : k < 8 ? v.y : k < 12 ? v.z : v.w;
        dst[k] = uint8_t(word >> ((k & 3) * 8));
    }
}

__device__ __forceinline__ uint32_t expand_binary4(uint32_t nibble, uint32_t left, uint32_t right) {
    // Four copies seven bits apart put one successive bit in each byte.
    const uint32_t spread = (nibble * 0x204081u) & 0x01010101u;
    return left ^ (spread * 255 & (left ^ right));
}

__global__ void decode_binary_rans(const Node* nodes, const uint2* jobs, uint32_t njobs,
                                   const uint8_t* wire, const uint32_t* tables,
                                   uint8_t* output, uint32_t* error) {
    const uint32_t job = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (job >= njobs) return;
    const uint32_t lane = threadIdx.x & 31;
    const uint2 task = jobs[job];
    const Node node = nodes[task.x];
    const uint8_t* src = wire + node.src;
    const uint32_t nb = (node.n + 7) / 8;
    const uint32_t left = uint8_t(node.left) * 0x01010101u;
    const uint32_t right = uint8_t(node.right) * 0x01010101u;
    RansInput<true> input(src, node.aux, lane);
    uint32_t state = u32le(src + 4 * lane), ones = 0;
    if (__any_sync(FULL, state < (1u << 15))) { fail(error); return; }
    const uint32_t* table = cache_table(tables + (node.kind & 15) * 2048, lane);
    // Full stripes have no inactive lanes and every output is aligned.
    if (((node.n & 255) | (task.y & 7)) == 0) {
        auto* out = reinterpret_cast<uint64_t*>(output + task.y);
        for (uint32_t base = 0; base < nb; base += 32) {
            const uint32_t entry = table[state & 2047];
            const uint32_t value = (entry & 255) ^ (node.kind >= 48 ? 255u : 0u);
            ones += __popc(value);
            const uint32_t lo = expand_binary4(value & 15, left, right);
            const uint32_t hi = expand_binary4(value >> 4, left, right);
            out[base + lane] = uint64_t(lo) | (uint64_t(hi) << 32);
            state = input.advance(state, entry, src, node.aux, lane);
        }
    } else {
        for (uint32_t base = 0; base < nb; base += 32) {
            const uint32_t entry = table[state & 2047];
            uint32_t value = entry & 255;
            if (node.kind >= 48) value ^= 255;
            const uint32_t pos = (base + lane) * 8;
            if (pos < node.n) {
                const uint32_t valid = min(8u, node.n - pos);
                ones += __popc(value & ((1u << valid) - 1));
                const uint32_t lo = expand_binary4(value & 15, left, right);
                const uint32_t hi = expand_binary4(value >> 4, left, right);
                const uint64_t packed = uint64_t(lo) | (uint64_t(hi) << 32);
                if (valid == 8 && ((task.y + pos) & 7) == 0)
                    *reinterpret_cast<uint64_t*>(output + task.y + pos) = packed;
                else for (uint32_t k = 0; k < valid; ++k)
                    output[task.y + pos + k] = uint8_t(packed >> (8 * k));
            }
            state = input.advance(state, entry, src, node.aux, lane);
        }
    }
    if (__any_sync(FULL, state != (1u << 15)) || input.cursor != node.aux) fail(error);
    for (int step = 16; step; step >>= 1)
        ones += __shfl_down_sync(FULL, ones, step);
    const uint32_t total = ones;
    if (lane == 0 && node.expected_right != FULL && total != node.expected_right) fail(error);
}

// Sparse binary roots are a fill plus validated exceptions, avoiding a dense bitmap.
__global__ void decode_binary_sparse(const Node* nodes, const uint2* jobs, const uint8_t* wire,
                                     uint8_t* output, uint32_t* error) {
    __shared__ uint32_t invalid;
    const uint2 task = jobs[blockIdx.x];
    const Node node = nodes[task.x];
    const uint8_t* src = wire + node.src;
    if (threadIdx.x == 0) {
        const uint32_t ones = node.kind == 17 ? node.aux : node.n - node.aux;
        invalid = node.aux > node.n || (node.expected_right != FULL && ones != node.expected_right);
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < node.aux; i += blockDim.x) {
        const uint32_t pos = u16le(src + 2 * i);
        if (pos >= node.n || (i && pos <= u16le(src + 2 * (i - 1)))) atomicExch(&invalid, 1u);
    }
    __syncthreads();
    if (invalid) { if (threadIdx.x == 0) fail(error); return; }
    const uint8_t common = uint8_t(node.kind == 17 ? node.left : node.right);
    const uint8_t rare = uint8_t(node.kind == 17 ? node.right : node.left);
    const uint64_t fill = common * 0x0101010101010101ull;
    for (uint32_t pos = 8 * threadIdx.x; pos < node.n; pos += 8 * blockDim.x) {
        if ((task.y & 7) == 0 && node.n - pos >= 8)
            *reinterpret_cast<uint64_t*>(output + task.y + pos) = fill;
        else for (uint32_t k = 0; k < 8 && pos + k < node.n; ++k) output[task.y + pos + k] = common;
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < node.aux; i += blockDim.x)
        output[task.y + u16le(src + 2 * i)] = rare;
}

__device__ void unpack_root(const uint4 root, const Tile tile, const uint8_t* wire,
                            const uint8_t* symbols, uint8_t* out) {
    const unsigned depth = root.w >> 16;
    for (unsigned i = threadIdx.x * 16; i < tile.n; i += 16 * blockDim.x) {
        uint4 v;
        switch (depth) {
            case 0: {
                const unsigned fill = root.y * 0x01010101u;
                v = make_uint4(fill, fill, fill, fill);
                break;
            }
            case 1: {
                // The last two-byte load may read into the zero guard.
                const uint32_t bits = u16le(wire + root.x + (tile.pos + i) / 8);
                const uint32_t left = uint8_t(root.y) * 0x01010101u;
                const uint32_t right = uint8_t(root.z) * 0x01010101u;
                v = make_uint4(expand_binary4(bits & 15, left, right),
                               expand_binary4((bits >> 4) & 15, left, right),
                               expand_binary4((bits >> 8) & 15, left, right),
                               expand_binary4(bits >> 12, left, right));
                break;
            }
#define FLAT(D) case D: v = decode_flat16<D>(wire, root.x, tile.pos + i, symbols + root.y); break
            FLAT(2); FLAT(3); FLAT(4); FLAT(5); FLAT(6); FLAT(7); FLAT(8);
#undef FLAT
            default: return;
        }
        store_window(out + tile.out + i, v, min(16u, tile.n - i));
    }
}

static bool packed_root(const Node& n) {
    // Collapsed children can still have a stored population. In that
    // case prepare() continues to validate it before this unpacker.
    return !n.kind || (n.kind >= 2 && n.kind <= 8)
        || (n.kind == 16 && (n.left & n.right & LEAF));
}

// Only the specialized tile list uses these tags. DIRECT16 always spans
// a full CTA. MERGE8 stores its output length in the low bits.
constexpr uint32_t DIRECT16 = 1u << 30;
constexpr unsigned DIRECT_BYTES = 256 * 16;
constexpr uint32_t MERGE8 = 1u << 31;
constexpr unsigned MERGE_BYTES = 256 * 8;

// A child supplies a contiguous run of at most eight values. The two child
// windows can each start at an arbitrary bit offset in their own stream.
static bool can_merge(const Node* nodes, uint32_t ref, unsigned depth) {
    if (ref & LEAF) return true;
    if (!depth) return false;
    const Node& n = nodes[ref];
    return n.n && (n.kind == 2 || (n.kind >= 16 && n.kind < 64 &&
        can_merge(nodes, n.left, depth - 1) && can_merge(nodes, n.right, depth - 1)));
}

__device__ __forceinline__ unsigned select4(unsigned ranks, unsigned mask, uint2 left, uint2 right) {
    return __byte_perm(__byte_perm(left.x, left.y, ranks),
                       __byte_perm(right.x, right.y, ranks), 0x3210u | (mask << 2));
}

__device__ __forceinline__ unsigned route_mask(unsigned bits) {
    const unsigned halves = ((bits & 255) * 4097u) & 0x000f000fu;
    const unsigned pairs = (halves * 65) & 0x03030303u;
    return (pairs * 9) & 0x11111111u;
}

// Spread the eight routing bits into nibbles. Multiplication computes the
// exclusive count of ones in each position (at most seven, so no carries).
// Subtract from the position for the corresponding count of zeros. Each
// nibble now selects a byte within the child chosen by that routing bit.
__device__ __forceinline__ uint2 merge8(unsigned bits, uint2 left, uint2 right) {
    const unsigned mask = route_mask(bits);
    const unsigned ones = mask * 0x11111110u;
    const unsigned zeros = 0x76543210u - ones;
    const unsigned ranks = zeros ^ ((ones ^ zeros) & (mask * 15));
    return make_uint2(select4(ranks, mask, left, right),
                      select4(ranks >> 16, mask >> 16, left, right));
}

__device__ __forceinline__ unsigned right_before(uint64_t entry, unsigned pos) {
    return unsigned(entry >> 32) + __popc(unsigned(entry) & ((1u << (pos & 31)) - 1));
}

template<unsigned DEPTH>
__device__ __forceinline__ uint2 gather8(unsigned ref, unsigned pos, const uint4* nodes,
        const uint8_t* wire, const uint8_t* symbols, const uint64_t* ranks) {
    if (ref & LEAF) {
        const unsigned fill = uint8_t(ref) * 0x01010101u;
        return make_uint2(fill, fill);
    }
    const uint4 node = __ldg(nodes + ref);
    const unsigned kind = node.w >> 16, last = (node.w & 65535u) - 1;
    // A window may contribute zero bytes, including when pos is already
    // one past the end. Clamp speculative rank loads to the node. Extra
    // raw bytes land in the wire guard and are discarded by the parent.
    pos = min(pos, last);
    if (kind == 2) {
        const unsigned bits = u32le(wire + node.x + pos / 4) >> ((pos & 3) * 2);
        const auto table = small_alphabet<2>(symbols + node.y);
        return make_uint2(small_flat4<2>(bits, table), small_flat4<2>(bits >> 8, table));
    }
    unsigned bits;
    if (kind == 1) {
        bits = u16le(wire + node.x + pos / 8) >> (pos & 7);
    } else {
        const unsigned w = pos / 32;
        const auto entry = __ldg(ranks + node.x + w);
        const unsigned hi = unsigned(__ldg(ranks + node.x + min(w + 1, last / 32)));
        bits = __funnelshift_r(unsigned(entry), hi, pos & 31);
        if constexpr (DEPTH > 1) {
            if (!(node.y & node.z & LEAF)) {
                const unsigned ones = right_before(entry, pos);
                const auto a = gather8<DEPTH - 1>(node.y, pos - ones, nodes, wire, symbols, ranks);
                const auto b = gather8<DEPTH - 1>(node.z, ones, nodes, wire, symbols, ranks);
                return merge8(bits, a, b);
            }
        }
    }
    const unsigned l = uint8_t(node.y) * 0x01010101u, r = uint8_t(node.z) * 0x01010101u;
    return make_uint2(expand_binary4(bits & 15, l, r), expand_binary4((bits >> 4) & 15, l, r));
}

template<bool LOCAL = false>
__device__ __forceinline__ uint8_t walk(const uint4* nodes, unsigned ref, unsigned pos,
        const uint8_t* wire, const uint8_t* symbols, const uint64_t* ranks, uint32_t* error) {
    while (!(ref & LEAF)) {
        const uint4 node = LOCAL ? nodes[ref] : __ldg(nodes + ref);
        if (pos >= (node.w & 65535)) { fail(error); return 0; }
        const uint32_t kind = node.w >> 16;
        if (kind == 16) {
            const unsigned index = node.x + pos / 32;
            const uint64_t entry = LOCAL ? ranks[index] : __ldg(ranks + index);
            const uint32_t bitmap = uint32_t(entry);
            const uint32_t bit = (bitmap >> (pos & 31)) & 1;
            const uint32_t before = uint32_t(entry >> 32) + __popc(bitmap & ((1u << (pos & 31)) - 1));
            pos = bit ? before : pos - before;
            ref = bit ? node.z : node.y;
            continue;
        }
        if (kind == 0) { ref = node.y; break; }
        if (kind == 1) {
            ref = ((wire[node.x + pos / 8] >> (pos & 7)) & 1) ? node.z : node.y;
            break;
        }
        // Full vertical tiles concatenate 64 independent bit streams.
        // The final partial tile uses ordinary horizontal packing.
        const uint32_t d = kind & 127;
        const bool vertical = pos < node.z;
        const uint32_t bit = (vertical ? pos / 64 : pos) * d;
        const uint32_t byte = vertical ? (bit / 8) * 64 + pos % 64 : bit / 8;
        const uint32_t shift = bit & 7;
        const uint8_t* src = wire + node.x + byte;
        uint32_t code = src[0];
        if (shift + d > 8) code |= uint32_t(src[vertical ? 64 : 1]) << 8;
        ref = symbols[node.y + ((code >> shift) & ((1u << d) - 1))];
        break;
    }
    return uint8_t(ref);
}

#include "broad.cuh"
#include "skew.cuh"
#include "groups.cuh"
#include "head.cuh"

__device__ __forceinline__ void native_tile(const uint4* nodes, Tile tile, const uint8_t* wire,
        const uint8_t* symbols, const uint64_t* ranks, uint8_t* out, uint32_t* error) {
    // Full aligned literal and raw windows need neither node loads nor traversal.
    if (tile.n == DIRECT16) {
        const unsigned fill = uint8_t(tile.root) * 0x01010101u;
        const uint4 v = (tile.root & LEAF) ? make_uint4(fill, fill, fill, fill)
            : __ldcs(reinterpret_cast<const uint4*>(wire + tile.pos) + threadIdx.x);
        __stcs(reinterpret_cast<uint4*>(out + tile.out) + threadIdx.x, v);
        return;
    }
    // Raw bypass blocks have no tree to walk. Keep a scalar tail for odd
    // block lengths or sliced outputs with unaligned addresses.
    if (!(tile.root & LEAF)) {
        const uint4 root = __ldg(nodes + tile.root);
        const unsigned kind = root.w >> 16;
        if (kind <= 8) {
            unpack_root(root, tile, wire, symbols, out);
            return;
        }
        if (kind == 9) {
            const uint8_t* src = wire + root.x + tile.pos;
            uint8_t* dst = out + tile.out;
            if (((root.x | tile.pos | tile.out | tile.n) & 3) == 0) {
                for (unsigned i = threadIdx.x; i < tile.n / 4; i += blockDim.x)
                    reinterpret_cast<uint32_t*>(dst)[i] = reinterpret_cast<const uint32_t*>(src)[i];
            } else {
                for (uint32_t i = threadIdx.x; i < tile.n; i += blockDim.x) dst[i] = src[i];
            }
            return;
        }
    }
    // Keep the merge separate from packed-root dispatch. Shorter live
    // ranges here keep the combined kernel at 32 registers on sm_90.
    if (tile.n & MERGE8) {
        const unsigned i = 8 * threadIdx.x;
        if (i >= (tile.n & ~MERGE8)) return;
        // Aligned groups of eight never cross a root rank word.
        const uint4 root = __ldg(nodes + tile.root);
        const unsigned pos = tile.pos + i;
        const uint64_t entry = __ldg(ranks + root.x + pos / 32);
        const unsigned bits = unsigned(entry) >> (pos & 31);
        const unsigned ones = right_before(entry, pos);
        const auto a = gather8<2>(root.y, pos - ones, nodes, wire, symbols, ranks);
        const auto b = gather8<2>(root.z, ones, nodes, wire, symbols, ranks);
        reinterpret_cast<uint2*>(out + tile.out)[threadIdx.x] = merge8(bits, a, b);
        return;
    }
    // Consecutive lanes follow consecutive positions, sharing rank words.
    for (uint32_t i = threadIdx.x; i < tile.n; i += blockDim.x) {
        out[tile.out + i] = walk(nodes, tile.root, tile.pos + i, wire, symbols, ranks, error);
    }
}

__global__ void decode_native(const uint4* __restrict__ nodes, const Tile* __restrict__ tiles,
                              const uint8_t* __restrict__ wire, const uint8_t* __restrict__ symbols,
                              const uint64_t* __restrict__ ranks, uint8_t* __restrict__ out,
                              uint32_t* error) {
    const Tile tile = tiles[blockIdx.x];
    if (cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*error).load(cuda::memory_order_relaxed)) return;
    native_tile(nodes, tile, wire, symbols, ranks, out, error);
}

// The directory gives the grid size before launch. Keep one CTA per
// run for large batches, and more independent tiles on short inputs.
// Never read a run before all its bitmap populations have been checked.
template<bool Whole, bool Single>
__global__ void decode_planned(const uint4* nodes, const Tile* runs, uint count,
        const uint8_t* wire, const uint8_t* symbols, const uint64_t* ranks,
        uint8_t* out, uint* error, uint* report) {
    const bool failed = cuda::atomic_ref<uint, cuda::thread_scope_device>(*error)
        .load(cuda::memory_order_relaxed) != 0;
    if (Whole ? __syncthreads_or(failed) : failed) {
        if (!blockIdx.x && !threadIdx.x) fail(report);
        return;
    }
    Tile tile = Whole ? runs[blockIdx.x] : planned_tile(runs, count, blockIdx.x);
    if constexpr (Whole) {
        tile.pos = 0;
        if (!(tile.root & LEAF) && !((tile.out | tile.n) & 7)) {
            const auto root = nodes[tile.root];
            if ((root.w >> 16) == 16 && !(root.y & root.z & LEAF)) {
                groups::merge_validated<Single, Single ? 1 : 4>(
                    nodes, tile, wire, symbols, ranks, out, report, nullptr);
                return;
            }
        }
    }
    native_tile(nodes, tile, wire, symbols, ranks, out, report);
}

constexpr uint32_t SMALL_BATCH = 2048;

struct Context {
    broad::Block* broad_blocks = nullptr;
    uint32_t nbroad = 0;
    skew::Chain* chains = nullptr;
    Tile* rare = nullptr;
    Tile* groups = nullptr;
    bool use_head = false;
    unsigned head_bytes = 0;
    unsigned levels = 1;
    uint32_t ngroups = 0;
    bool single_level = true, local_scan = false;
    uint32_t nchains = 0, nrare = 0;
    bool literal = false;
    bool all_raw = true;
    bool grouped_rans = false;
    uint2 *rans = nullptr, *sparse = nullptr;
    uint32_t *other = nullptr;
    uint32_t nrans = 0, nsparse = 0, nother = 0;
#ifdef PIVCO_COST
    uint64_t rank_words = 0, fast_words = 0;
#endif
    uint4* compact = nullptr;
    Tile* fast_tiles = nullptr;
    uint32_t nfast = 0;
    cudaStream_t stream = nullptr;
    cudaStream_t binary = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr;
    Node* nodes = nullptr;
    Tile* tiles = nullptr;
    uint32_t *jobs = nullptr, *tables = nullptr, *error = nullptr;
    uint8_t *wire = nullptr, *symbols = nullptr, *out = nullptr;
    uint64_t* packed_ranks = nullptr;
    uint32_t ntiles = 0, njobs = 0;
    size_t len = 0;
    ~Context() {
        if (stream) cudaStreamDestroy(stream);
        if (binary) cudaStreamDestroy(binary);
        if (fork) cudaEventDestroy(fork);
        if (join) cudaEventDestroy(join);
        cudaFree(broad_blocks);
        cudaFree(chains); cudaFree(rare); cudaFree(groups);
        cudaFree(rans); cudaFree(sparse); cudaFree(other);
        cudaFree(fast_tiles); cudaFree(compact);
        cudaFree(nodes); cudaFree(tiles); cudaFree(jobs); cudaFree(tables);
        cudaFree(packed_ranks); cudaFree(wire); cudaFree(symbols); cudaFree(out); cudaFree(error);
    }
};

template<class T> cudaError_t allocate(T*& ptr, size_t n) {
    return cudaMalloc(&ptr, (n ? n : 1) * sizeof(T));
}
template<class T> cudaError_t upload(T*& ptr, const T* src, size_t n) {
    auto status = allocate(ptr, n);
    if (status != cudaSuccess || !n) return status;
    return cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice);
}

#define CHECK(call) do { auto status = (call); if (status != cudaSuccess) return int(status); } while (0)

extern "C" int pivco_cuda_create(Context** result, const Node* nodes, size_t nnodes,
    const Tile* tiles, size_t ntiles,
    const uint32_t* jobs, size_t njobs, const uint8_t* wire, size_t nwire,
    const uint8_t* symbols, size_t nsymbols, const uint32_t* tables, size_t words,
    size_t len) {
    auto* ctx = new (std::nothrow) Context;
    if (!ctx) return int(cudaErrorMemoryAllocation);
    *result = ctx; // caller owns cleanup even on a partially initialized context
    ctx->njobs = uint32_t(njobs); ctx->ntiles = uint32_t(ntiles);
    ctx->len = len;
    CHECK(cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking));
    // Avoid exceptions across the C ABI on large plans.
    std::unique_ptr<uint4[]> compact(new (std::nothrow) uint4[nnodes]);
    if (!compact) return int(cudaErrorMemoryAllocation);
    for (size_t i = 0; i < nnodes; ++i) compact[i] = native_node(nodes[i]);
    // Direct unpackers normally coalesce all tiles of a block into one CTA.
    // Short columns have too few blocks to keep the GPU busy. Use two
    // 256-thread x 16-byte iterations per CTA for 2- and 3-bit roots there.
    const bool split_small = len <= (8u << 20);
    // General traversal retains the original list.
    std::unique_ptr<Tile[]> fast(new (std::nothrow) Tile[ntiles]);
    if (!fast) return int(cudaErrorMemoryAllocation);
    std::unique_ptr<uint2[]> rans(new (std::nothrow) uint2[njobs]);
    std::unique_ptr<uint2[]> sparse(new (std::nothrow) uint2[njobs]);
    // At most three unused warp slots per nonempty bucket. DecodePlan
    // emits at most one job per node and reserves the high bit for leaves.
    constexpr size_t padding = BITMAP_BUCKETS * (BITMAP_WARPS - 1);
    std::unique_ptr<uint32_t[]> other(new (std::nothrow) uint32_t[njobs + padding]);
    std::unique_ptr<bool[]> direct(new (std::nothrow) bool[nnodes]());
    if (!rans || !sparse || !other || !direct) return int(cudaErrorMemoryAllocation);
    // Whole-block paths need enough independent blocks to fill the device.
    const size_t capacity = split_small ? 0 : len / skew::MIN_ROWS;
    std::unique_ptr<skew::Chain[]> chains(new (std::nothrow) skew::Chain[capacity]());
    std::unique_ptr<Tile[]> rare(new (std::nothrow) Tile[capacity]);
    std::unique_ptr<broad::Block[]> blocks(new (std::nothrow) broad::Block[capacity]);
    int shared_limit = 0;
    if (capacity) {
        int device;
        CHECK(cudaGetDevice(&device));
        CHECK(cudaDeviceGetAttribute(&shared_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    }
    // With mostly flat roots, a handful of split blocks can share the
    // native tile launch. Avoid a separate, underfilled whole-block grid.
    const size_t target = std::min<size_t>(len / 2, 16u << 20);
    size_t split_rows = 0;
    if (shared_limit >= int(groups::SINGLE_BYTES)) {
        for (size_t i = 0; i < ntiles && split_rows < target; ++i) {
            const Tile& tile = tiles[i];
            if (tile.pos || (tile.root & LEAF)) continue;
            const Node& root = nodes[tile.root];
            if (root.kind >= 16 && root.kind < 64 && !(root.left & root.right & LEAF))
                split_rows += root.n;
        }
    }
    const bool use_groups = capacity && split_rows >= target;
    if (use_groups && shared_limit >= int(groups::DEEP_BYTES)) {
        size_t third = 0, fourth = 0;
        for (size_t i = 0; i < ntiles; ++i)
            if (!tiles[i].pos) groups::count_deep(nodes, tiles[i].root, 0, third, fourth);
        // GH200 crossover for paying the extra barriers and register
        // pressure on the entire grid. Levels exclude the root merge.
        if (third >= len / 16) ctx->levels = fourth >= len / 12 ? 4 : 2;
    }
    unsigned raw_groups = 0;
    std::unique_ptr<Tile[]> group_tiles(new (std::nothrow) Tile[capacity]);
    if (!group_tiles || !chains || !rare || !blocks) return int(cudaErrorMemoryAllocation);
    // The planner emits consecutive tiles per root in both lists.
    uint32_t dispatched = LEAF;
    for (size_t i = 0; i < ntiles; ++i) {
        Tile tile = tiles[i];
        // A leaf pair below a deeper split still needs its ranks.
        // Mark only whole-block roots for direct expansion.
        if (!(tile.root & LEAF)) {
            const Node& root = nodes[tile.root];
            if (root.kind >= 17 && root.kind < 64 && (root.left & root.right & LEAF)) {
                if (!tile.pos) {
                    const uint2 job = make_uint2(tile.root, tile.out);
                    if (root.kind < 32) sparse[ctx->nsparse++] = job;
                    else rans[ctx->nrans++] = job;
                    direct[tile.root] = true;
                }
                continue;
            }
            if (tile.root == dispatched) continue;
            if (capacity && !tile.pos && root.kind >= 16 && root.kind < 64 &&
                root.n >= skew::MIN_ROWS && !(tile.out & 7) &&
                (!(root.n & 7) || size_t(tile.out) + root.n == len)) {
                if (skew::rare_branch(root, nodes) && !can_merge(nodes, tile.root, 3)) {
                    tile.n = root.n;
                    rare[ctx->nrare++] = tile;
                    dispatched = tile.root;
                    continue;
                }
                // On GH200, short chains with a raw root favor the
                // register path. Stage longer chains with small tails.
                auto& chain = chains[ctx->nchains];
                const bool is_chain = skew::plan_chain(nodes, tile.root, tile.out, chain);
                const bool prefer_chain = is_chain && root.kind == 16 && chain.depth <= 6;
                if (use_groups && !prefer_chain && groups::plan(root, nodes, ctx->levels)) {
                    const bool nested = groups::needs_merge(nodes, root.left) ||
                                        groups::needs_merge(nodes, root.right);
                    if (!nested || shared_limit >= int(groups::SHARED_BYTES)) {
                        ctx->single_level &= !nested;
                        raw_groups += root.kind == 16;
                        tile.n = root.n;
                        if (ctx->levels == 1) tile.pos = groups::parallel_width(root, nodes);
                        group_tiles[ctx->ngroups++] = tile;
                        dispatched = tile.root;
                        continue;
                    }
                }
                if (is_chain) {
                    ++ctx->nchains;
                    dispatched = tile.root;
                    continue;
                }
                if (broad::plan(blocks[ctx->nbroad], nodes, tile)) {
                    ++ctx->nbroad;
                    dispatched = tile.root;
                    continue;
                }
            }
            // Leaf pairs and packed roots have direct unpackers. For
            // shallow splits, pair adjacent 1024-byte tiles. Other shapes
            // and unaligned outputs keep the scalar traversal.
            if (root.kind >= 16 && root.kind < 64 && !(root.left & root.right & LEAF) &&
                !((tile.out | root.n) & 7) && can_merge(nodes, tile.root, 3)) {
                if (tile.pos % MERGE_BYTES) continue;
                tile.n = std::min(MERGE_BYTES, root.n - tile.pos) | MERGE8;
            }
        }
        // Coalesce four full 1024-byte tiles into one vector copy or fill.
        // Keep partial windows and misaligned slices on the original path.
        // A literal root can recur across blocks, so check positions too.
        const bool literal = tile.root & LEAF;
        if ((literal || nodes[tile.root].kind == 9) && !(tile.out & 15)) {
            const unsigned src = literal ? 0 : nodes[tile.root].src + tile.pos;
            unsigned bytes = 0;
            size_t end = i;
            while (end < ntiles && bytes < DIRECT_BYTES &&
                   tiles[end].root == tile.root && tiles[end].pos == tile.pos + bytes &&
                   tiles[end].out == tile.out + bytes) {
                bytes += tiles[end++].n;
            }
            if (bytes == DIRECT_BYTES && !(src & 15)) {
                // DIRECT16 carries an absolute wire offset in pos.
                fast[ctx->nfast++] = Tile{tile.root, src, tile.out, DIRECT16};
                i = end - 1;
                continue;
            }
        }
        if (!(tile.root & LEAF) && packed_root(nodes[tile.root])) {
            const Node& root = nodes[tile.root];
            if (split_small && (root.kind == 2 || root.kind == 3)) {
                constexpr uint32_t window = 8192;
                if (tile.pos % window) continue;
                tile.n = std::min(window, root.n - tile.pos);
            } else {
                if (tile.pos) continue;
                tile.n = root.n;
            }
        }
        fast[ctx->nfast++] = tile;
    }
    // A homogeneous literal/packed split can fuse the entropy pass
    // with unpacking, including the small tails from the rare queue.
    if (ctx->single_level) {
        ctx->use_head = head::plan(nodes, group_tiles.get(), ctx->ngroups,
                                    rare.get(), ctx->nrare, ctx->head_bytes);
        if (ctx->use_head) {
            std::copy_n(rare.get(), ctx->nrare, group_tiles.get() + ctx->ngroups);
            ctx->ngroups += ctx->nrare;
            ctx->nrare = 0;
            for (unsigned i = 0; i < ctx->ngroups; ++i) direct[group_tiles[i].root] = true;
        }
    }
    // A few rare branches underfill a second grid. Keep them in the
    // existing nested merge launch when all their subtrees fit.
    if (!ctx->single_level && ctx->nrare && ctx->nrare <= ctx->ngroups / 4) {
        bool fits = true;
        for (unsigned i = 0; i < ctx->nrare; ++i)
            fits &= groups::plan(nodes[rare[i].root], nodes, ctx->levels);
        if (fits) {
            std::copy_n(rare.get(), ctx->nrare, group_tiles.get() + ctx->ngroups);
            ctx->ngroups += ctx->nrare;
            ctx->nrare = 0;
        }
    }
    // With literal left children, only the right subtree needs staging.
    // Check after folding rare branches into the same grid.
    ctx->literal = ctx->levels == 1 && !ctx->single_level;
    for (unsigned i = 0; ctx->literal && i < ctx->ngroups; ++i) {
        const Node& root = nodes[group_tiles[i].root];
        ctx->literal = (root.left & LEAF) && !(root.right & LEAF);
    }
    // All blocks in a launch reserve the same scratch space. The extra
    // 8 KiB for ranks pays off when most roots can skip preparation.
    // Entropy roots and child bitmaps still go through normal validation.
    ctx->local_scan = ctx->single_level && raw_groups && raw_groups * 2 >= ctx->ngroups;
    if (ctx->local_scan) {
        for (unsigned i = 0; i < ctx->ngroups; ++i) {
            const unsigned root = group_tiles[i].root;
            if (nodes[root].kind == 16) direct[root] = true;
        }
    }
    for (size_t i = 0; i < njobs; ++i) {
        if (direct[jobs[i]]) continue;
        other[ctx->nother++] = jobs[i];
        ctx->all_raw &= nodes[jobs[i]].kind == 16;
        ctx->grouped_rans |= nodes[jobs[i]].kind >= 32;
    }
#ifdef PIVCO_COST
    for (size_t i = 0; i < njobs; ++i)
        ctx->rank_words += (nodes[jobs[i]].n + 31) / 32;
    for (size_t i = 0; i < ctx->nother; ++i)
        ctx->fast_words += (nodes[other[i]].n + 31) / 32;
#endif
    if (ctx->nbroad) CHECK(upload(ctx->broad_blocks, blocks.get(), ctx->nbroad));
    if (ctx->nchains) CHECK(upload(ctx->chains, chains.get(), ctx->nchains));
    if (ctx->ngroups) {
        if (!ctx->single_level) {
            const auto kernel = groups::nested_kernel(ctx->levels, ctx->all_raw, ctx->literal);
            CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       groups::nested_bytes(ctx->levels)));
        }
        CHECK(upload(ctx->groups, group_tiles.get(), ctx->ngroups));
    }
    if (ctx->nrare) CHECK(upload(ctx->rare, rare.get(), ctx->nrare));
    if (ctx->nrans) CHECK(upload(ctx->rans, rans.get(), ctx->nrans));
    if (ctx->nsparse) CHECK(upload(ctx->sparse, sparse.get(), ctx->nsparse));
    // Group large batches by decreasing bitmap length and then by table.
    // A stable counting sort keeps the original order inside each bucket.
    // Align bucket starts so every warp in a block uses the same
    // shared table. FULL slots never read a node or write a rank.
    ctx->grouped_rans &= ctx->nother > SMALL_BATCH;
    if (ctx->grouped_rans) {
        auto bucket = [](const Node& node) {
            if (node.kind < 32) return 64u;
            return ((32768 - node.n) / 8192) * 16 + (node.kind & 15);
        };
        uint32_t offsets[BITMAP_BUCKETS] = {};
        for (size_t i = 0; i < ctx->nother; ++i) ++offsets[bucket(nodes[other[i]])];
        uint32_t offset = 0;
        for (auto& n : offsets) {
            const uint32_t size = n;
            n = offset;
            offset += size;
            while (offset % BITMAP_WARPS) other[offset++] = FULL;
        }
        ctx->nother = offset;
        for (size_t i = 0; i < njobs; ++i)
            if (!direct[jobs[i]]) other[offsets[bucket(nodes[jobs[i]])]++] = jobs[i];
    }
    if (ctx->nother) CHECK(upload(ctx->other, other.get(), ctx->nother));
    CHECK(upload(ctx->fast_tiles, fast.get(), ctx->nfast));
    CHECK(upload(ctx->compact, compact.get(), nnodes));
    CHECK(upload(ctx->nodes, nodes, nnodes)); CHECK(upload(ctx->tiles, tiles, ntiles));
    CHECK(upload(ctx->jobs, jobs, njobs));
    CHECK(allocate(ctx->wire, nwire + 16));
    if (nwire) CHECK(cudaMemcpy(ctx->wire, wire, nwire, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(ctx->wire + nwire, 0, 16));
    CHECK(upload(ctx->symbols, symbols, nsymbols));

    CHECK(upload(ctx->tables, tables, 16 * 2048));
    CHECK(allocate(ctx->packed_ranks, words));
    // The last aligned block may end with a partial eight-byte merge.
    // Only the logical output bytes are exposed to callers.
    if (len > SIZE_MAX - 7) return int(cudaErrorInvalidValue);
    CHECK(allocate(ctx->out, (len + 7) & ~size_t(7)));
    CHECK(allocate(ctx->error, 1));
    // cudaMemcpy and cudaMemset above use the default stream. The decoder
    // runs on an independent nonblocking stream after construction.
    CHECK(cudaStreamSynchronize(nullptr));
    // Direct binary roots own disjoint output blocks and need no ranks.
    // Leave native traversal on the same branch as its rank preparation.
    if ((ctx->nrans && ctx->nsparse) ||
        ((ctx->nrans || ctx->nsparse) && (ctx->nfast || ctx->nother))) {
        CHECK(cudaStreamCreateWithFlags(&ctx->binary, cudaStreamNonBlocking));
        CHECK(cudaEventCreateWithFlags(&ctx->fork, cudaEventDisableTiming));
        CHECK(cudaEventCreateWithFlags(&ctx->join, cudaEventDisableTiming));
    }
    return 0;
}

#ifdef PIVCO_COST
// Mirror launch() below. Include the reset and count each rank word once.
extern "C" void pivco_cuda_work(const Context* ctx, bool specialized, uint64_t* work) {
    work[0] = 1 + (specialized
        ? bool(ctx->nrans) + bool(ctx->nsparse) + bool(ctx->nother) +
          bool(ctx->ngroups) + bool(ctx->nrare) + bool(ctx->nchains) + bool(ctx->nbroad) + bool(ctx->nfast)
        : bool(ctx->njobs) + bool(ctx->ntiles));
    work[1] = specialized ? ctx->fast_words : ctx->rank_words;
}
#endif

static int launch(Context* ctx, bool specialized, cudaStream_t stream) {
    CHECK(cudaMemsetAsync(ctx->error, 0, sizeof(uint32_t), stream));
    constexpr unsigned threads = BITMAP_WARPS * 32;
    // Fork after resetting the shared error flag, then join before readback.
    const auto binary = specialized ? ctx->binary : nullptr;
    if (binary) {
        CHECK(cudaEventRecord(ctx->fork, stream));
        CHECK(cudaStreamWaitEvent(binary, ctx->fork));
    }
    if (specialized && ctx->nrans)
        decode_binary_rans<<<(ctx->nrans + BITMAP_WARPS - 1) / BITMAP_WARPS, threads, 0, binary ? binary : stream>>>(
            ctx->nodes, ctx->rans, ctx->nrans, ctx->wire, ctx->tables, ctx->out, ctx->error);
    if (specialized && ctx->nsparse) {
        // Short blocks with a few exceptions waste most lanes in a large CTA.
        const unsigned sparse_threads = ctx->len <= size_t(ctx->nsparse) * 4096 ? 64 : 256;
        decode_binary_sparse<<<ctx->nsparse, sparse_threads, 0, binary && !ctx->nrans ? binary : stream>>>(
            ctx->nodes, ctx->sparse, ctx->wire, ctx->out, ctx->error);
    }
    const auto count = specialized ? ctx->nother : ctx->njobs;
    const unsigned blocks = (count + BITMAP_WARPS - 1) / BITMAP_WARPS;
    const auto jobs = specialized ? ctx->other : ctx->jobs;
    // Below this crossover on GH200, prioritize per-bitmap latency.
    const bool small = specialized && count <= SMALL_BATCH;
    if (count && small && ctx->all_raw) prepare_raw<<<count, 256, 0, stream>>>(
        ctx->nodes, jobs, ctx->wire, ctx->packed_ranks, ctx->error);
    else if (count && small) prepare<TableCache::Warp><<<blocks, threads, 0, stream>>>(
        ctx->nodes, jobs, count, ctx->wire, ctx->tables, ctx->packed_ranks, ctx->error);
    else if (specialized && ctx->grouped_rans)
        prepare<TableCache::Block><<<blocks, threads, 0, stream>>>(
            ctx->nodes, jobs, count, ctx->wire, ctx->tables, ctx->packed_ranks, ctx->error);
    else if (count) prepare<TableCache::None><<<blocks, threads, 0, stream>>>(
        ctx->nodes, jobs, count, ctx->wire, ctx->tables, ctx->packed_ranks, ctx->error);
    if (specialized && ctx->ngroups) {
        if (ctx->use_head) {
            head::decode<<<ctx->ngroups, head::THREADS, ctx->head_bytes, stream>>>(
                ctx->nodes, ctx->compact, ctx->groups, ctx->wire, ctx->symbols, ctx->tables,
                ctx->out, ctx->error);
        } else if (ctx->single_level) {
            const auto bytes = ctx->local_scan ? groups::SINGLE_BYTES : groups::LEVEL * sizeof(uint4);
            // scan_raw uses exactly eight warps and shared warp counts.
            const unsigned threads = ctx->local_scan ? 256 : 384;
            groups::decode<true><<<ctx->ngroups, threads, bytes, stream>>>(
                ctx->compact, ctx->groups, ctx->wire, ctx->symbols, ctx->packed_ranks, ctx->out,
                ctx->error, ctx->local_scan ? ctx->nodes : nullptr);
        } else {
            const auto kernel = groups::nested_kernel(ctx->levels, ctx->all_raw, ctx->literal);
            const unsigned bytes = groups::nested_bytes(ctx->levels);
            const unsigned threads = ctx->levels == 4 && !ctx->all_raw
                ? groups::DEEP_THREADS : groups::NESTED_THREADS;
            kernel<<<ctx->ngroups, threads, bytes, stream>>>(
                ctx->compact, ctx->groups, ctx->wire, ctx->symbols, ctx->packed_ranks, ctx->out,
                ctx->error, ctx->nodes);
        }
    }
    if (specialized && ctx->nrare) skew::decode_rare<<<ctx->nrare, 256, 0, stream>>>(
        ctx->compact, ctx->rare, ctx->wire, ctx->symbols, ctx->packed_ranks, ctx->out, ctx->error);
    if (specialized && ctx->nchains) skew::decode_chains<<<ctx->nchains, 256, 0, stream>>>(
        ctx->chains, ctx->packed_ranks, ctx->wire, ctx->out, ctx->error);
    if (specialized && ctx->nbroad) broad::decode_cached<<<ctx->nbroad, 512, 0, stream>>>(
        ctx->compact, ctx->broad_blocks, ctx->wire, ctx->symbols, ctx->packed_ranks, ctx->out, ctx->error);
    if (specialized && ctx->nfast) decode_native<<<ctx->nfast, 256, 0, stream>>>(
        ctx->compact, ctx->fast_tiles, ctx->wire, ctx->symbols, ctx->packed_ranks, ctx->out, ctx->error);
    else if (!specialized && ctx->ntiles) decode<<<ctx->ntiles, 256, 0, stream>>>(
        ctx->nodes, ctx->tiles, ctx->wire, ctx->symbols, ctx->packed_ranks, ctx->out, ctx->error);
    if (binary) {
        CHECK(cudaEventRecord(ctx->join, binary));
        CHECK(cudaStreamWaitEvent(stream, ctx->join));
    }
    return int(cudaGetLastError());
}

static int download(Context* ctx, uint8_t* out) {
    uint32_t error = 0;
    CHECK(cudaMemcpyAsync(&error, ctx->error, sizeof(error), cudaMemcpyDeviceToHost, ctx->stream));
    CHECK(cudaStreamSynchronize(ctx->stream));
    // Validate before copying output: a rejected entropy stream can leave the output
    // allocation unwritten. Never expose uninitialized device memory on an error path.
    if (error) return -1;
    if (out && ctx->len) {
        CHECK(cudaMemcpyAsync(out, ctx->out, ctx->len, cudaMemcpyDeviceToHost, ctx->stream));
        CHECK(cudaStreamSynchronize(ctx->stream));
    }
    return 0;
}

// Opt in once per workspace. GPUs with less shared memory keep the
// compact per-tile kernel, including its packed root unpackers.
static int enable_merges(bool& enabled) {
    int device, limit;
    CHECK(cudaGetDevice(&device));
    CHECK(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    enabled = limit >= int(groups::DEEP_BYTES);
    if (enabled) {
        auto kernel = decode_planned<true, false>;
        CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   groups::DEEP_BYTES));
    }
    return 0;
}

// Keep modest headroom on growth for slightly varying batch sizes.
// Cap the extra budget per allocation, especially for pinned host memory.
static size_t grown(size_t capacity, size_t required) {
    return std::max(required, capacity + std::min(capacity / 4, size_t(8) << 20));
}

// Mapped memory is the actual source and destination of the kernels. The
// host and device aliases need not have the same virtual address.
struct Mapped {
    uint8_t *host = nullptr, *gpu = nullptr;
    size_t capacity = 0;
    ~Mapped() { if (host) cudaFreeHost(host); }

    int reserve(size_t bytes) {
        if (bytes <= capacity) return 0;
        bytes = grown(capacity, bytes);
        uint8_t *ptr = nullptr, *alias = nullptr;
        CHECK(cudaHostAlloc(&ptr, bytes, cudaHostAllocMapped));
        auto status = cudaHostGetDevicePointer(&alias, ptr, 0);
        if (status != cudaSuccess) {
            cudaFreeHost(ptr);
            return int(status);
        }
        if (host) cudaFreeHost(host);
        host = ptr;
        gpu = alias;
        capacity = bytes;
        return 0;
    }
};

// Mirror the Rust element counts and typed views of a single pinned allocation.
struct MetadataSize { size_t runs, shapes, symbols; };
struct Metadata {
    PlanRun* plans;
    uint* shapes;
    uint8_t* symbols;
};

static Metadata bind_metadata(uint8_t* base, MetadataSize cap) {
    auto* plans = reinterpret_cast<PlanRun*>(base);
    auto* shapes = reinterpret_cast<uint*>(plans + cap.runs);
    return {plans, shapes, reinterpret_cast<uint8_t*>(shapes + cap.shapes)};
}

struct Workspace {
    Mapped input, output, metadata;
    Metadata bindings{};
    bool reset_error = true;
    bool merges = false;
    cudaStream_t stream = nullptr;
    cudaEvent_t done = nullptr;
    uint* tables = nullptr;
    uint8_t* arena = nullptr;
    size_t capacity = 0;
    ~Workspace() {
        // A caller may drop its workspace without collecting the output.
        // Finish GPU reads before releasing the mapped allocations.
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
        if (done) cudaEventDestroy(done);
        cudaFree(tables);
        cudaFree(arena);
    }
};

extern "C" int pivco_workspace_create(Workspace** result, const uint* tables) {
    auto* w = new (std::nothrow) Workspace;
    if (!w) return int(cudaErrorMemoryAllocation);
    *result = w;
    CHECK(cudaStreamCreateWithFlags(&w->stream, cudaStreamNonBlocking));
    CHECK(cudaEventCreateWithFlags(&w->done, cudaEventDisableTiming | cudaEventBlockingSync));
    CHECK(enable_merges(w->merges));
    CHECK(allocate(w->tables, 16 * 2048));
    // The source is static. Stream ordering covers the first decode.
    return int(cudaMemcpyAsync(w->tables, tables, 16 * 2048 * sizeof(uint),
                               cudaMemcpyHostToDevice, w->stream));
}

extern "C" void pivco_workspace_destroy(Workspace* w) { delete w; }

extern "C" int pivco_workspace_input(Workspace* w, size_t len, uint8_t** data) {
    // The final 16-symbol window rounds its last load to a 4-byte
    // boundary. Containers can start at any byte in a mapped batch.
    if (len + 20 > w->input.capacity) {
        CHECK(w->input.reserve(len + 20));
        // Rust exposes an initialized slice. Only clear a new allocation.
        std::memset(w->input.host, 0, w->input.capacity);
    }
    *data = w->input.host;
    return 0;
}

// Rust writes metadata directly through the host alias. The GPU uses the
// same offsets through the device alias, including on discrete devices.
extern "C" int pivco_workspace_metadata(Workspace* w, MetadataSize cap, Metadata* host) {
    static_assert(sizeof(size_t) == 8);
    const size_t bytes = cap.runs * sizeof(PlanRun) + cap.shapes * sizeof(uint) + cap.symbols;
    CHECK(w->metadata.reserve(bytes));
    *host = bind_metadata(w->metadata.host, cap);
    w->bindings = bind_metadata(w->metadata.gpu, cap);
    return 0;
}

extern "C" int pivco_workspace_reserve(Workspace* w, uint count, uint nodes, uint words, size_t len) {
    const size_t bytes = 16 + nodes * sizeof(uint4) + words * sizeof(uint64_t) + count * sizeof(Tile)
        + nodes * sizeof(Node);
    if (bytes > w->capacity) {
        uint8_t* arena = nullptr;
        const size_t capacity = grown(w->capacity, bytes);
        CHECK(allocate(arena, capacity));
        cudaFree(w->arena);
        w->arena = arena;
        w->capacity = capacity;
        w->reset_error = true;
    }
    return w->output.reserve(len + 128);
}

extern "C" int pivco_workspace_submit(Workspace* w, uint count, uint run_count, uint nodes, uint tiles,
        uint words, bool root_only) {
    auto* compact = reinterpret_cast<uint4*>(w->arena + 16);
    auto* ranks = reinterpret_cast<uint64_t*>(compact + nodes);
    auto* runs = reinterpret_cast<Tile*>(ranks + words);
    auto* descriptors = reinterpret_cast<Node*>(runs + count);
    // The first output cache line holds a mapped, failure-only report.
    // The host reads it only after the event establishes completion.
    auto* error = reinterpret_cast<uint*>(w->arena);
    auto* report = reinterpret_cast<uint*>(w->output.gpu);
    *reinterpret_cast<uint*>(w->output.host) = 0;
    const auto stream = w->stream;
    auto submit = [&]() -> int {
        if (w->reset_error) CHECK(cudaMemsetAsync(error, 0, sizeof(uint), stream));
        const auto& [plans, shapes, symbols] = w->bindings;
        const auto* wire = w->input.gpu;
        const auto* tables = w->tables;
        auto* out = w->output.gpu + 128;
        constexpr unsigned threads = BITMAP_WARPS * 32;
        const unsigned grid = (count - 1) / BITMAP_WARPS + 1;
        if (root_only) {
            plan_prepare<<<grid, threads, 0, stream>>>(wire, descriptors, runs, error,
                shapes, plans, run_count, count, tables, ranks, compact);
        } else {
            plan_blocks<<<grid, threads, 0, stream>>>(wire, descriptors, runs,
                error, shapes, plans, run_count, count, compact);
            CHECK(cudaGetLastError());
            prepare<TableCache::None, true><<<(nodes + BITMAP_WARPS - 1) / BITMAP_WARPS, threads, 0, stream>>>(
                descriptors, nullptr, nodes, wire, tables, ranks, error);
        }
        CHECK(cudaGetLastError());
        if (w->merges && tiles >= 4096) {
            auto kernel = root_only ? decode_planned<true, true> : decode_planned<true, false>;
            const unsigned bytes = root_only ? groups::LEVEL * sizeof(uint4) : groups::DEEP_BYTES;
            kernel<<<count, groups::DEEP_THREADS, bytes, stream>>>(
                compact, runs, count, wire, symbols, ranks, out, error, report);
        } else {
            decode_planned<false, false><<<tiles, 256, 0, stream>>>(
                compact, runs, count, wire, symbols, ranks, out, error, report);
        }
        CHECK(cudaGetLastError());
        return int(cudaEventRecord(w->done, stream));
    };
    const int status = submit();
    w->reset_error = true;
    if (status) {
        // Do not release host borrows with earlier launches still in flight.
        cudaStreamSynchronize(stream);
    }
    return status;
}

extern "C" int pivco_workspace_ready(Workspace* w, bool* ready) {
    const auto status = cudaEventQuery(w->done);
    *ready = status == cudaSuccess;
    return status == cudaErrorNotReady ? 0 : int(status);
}

extern "C" int pivco_workspace_finish(Workspace* w, bool wait, const uint8_t** result) {
    // Rust skips synchronization only after a successful query of this event.
    const auto status = wait ? cudaEventSynchronize(w->done) : cudaSuccess;
    if (status != cudaSuccess) {
        cudaStreamSynchronize(w->stream);
        return int(status);
    }
    if (*reinterpret_cast<const uint*>(w->output.host)) return -1;
    // A successful traversal implies the device flag is still clear.
    w->reset_error = false;
    *result = w->output.host + 128;
    return 0;
}

// A captured batch borrows all decoder contexts. Fork from one stream and
// join every branch before ending capture. Each column owns its workspace.
struct Batch {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;
    std::unique_ptr<Context*[]> columns;
    size_t count;
    ~Batch() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
    }
};

extern "C" void pivco_cuda_batch_destroy(Batch* batch) { delete batch; }

extern "C" int pivco_cuda_batch_create(Batch** result, Context* const* columns, size_t count,
                                       size_t streams) {
    if (!streams || streams > count) return int(cudaErrorInvalidValue);
    std::unique_ptr<Batch> batch(new (std::nothrow) Batch);
    if (!batch) return int(cudaErrorMemoryAllocation);
    batch->columns.reset(new (std::nothrow) Context*[count]);
    if (!batch->columns) return int(cudaErrorMemoryAllocation);
    std::copy_n(columns, count, batch->columns.get());
    batch->count = count;
    CHECK(cudaEventCreate(&batch->start));
    CHECK(cudaEventCreate(&batch->stop));
    struct Link {
        cudaEvent_t event = nullptr;
        ~Link() { if (event) cudaEventDestroy(event); }
    };
    std::unique_ptr<Link[]> links(new (std::nothrow) Link[streams]);
    if (!links) return int(cudaErrorMemoryAllocation);
    for (size_t i = 0; i < streams; ++i)
        CHECK(cudaEventCreateWithFlags(&links[i].event, cudaEventDisableTiming));
    const auto main = columns[0]->stream;
    auto capture = [&]() -> int {
        CHECK(cudaEventRecord(links[0].event, main));
        for (size_t i = 1; i < streams; ++i)
            CHECK(cudaStreamWaitEvent(columns[i]->stream, links[0].event));
        for (size_t i = 0; i < count; ++i) {
            int status = launch(columns[i], true, columns[i % streams]->stream);
            if (status) return status;
        }
        for (size_t i = 1; i < streams; ++i) {
            CHECK(cudaEventRecord(links[i].event, columns[i]->stream));
            CHECK(cudaStreamWaitEvent(main, links[i].event));
        }
        return 0;
    };
    CHECK(cudaStreamBeginCapture(main, cudaStreamCaptureModeThreadLocal));
    const int status = capture();
    const auto end = cudaStreamEndCapture(main, &batch->graph);
    if (status) return status;
    CHECK(end);
    CHECK(cudaGraphInstantiate(&batch->exec, batch->graph, 0));
    *result = batch.release();
    return 0;
}

extern "C" int pivco_cuda_batch_decode(Batch* batch, uint8_t* const* out, unsigned repeats, float* ms) {
    const auto stream = batch->columns[0]->stream;
    if (ms) {
        CHECK(cudaGraphLaunch(batch->exec, stream));
        for (size_t i = 0; i < batch->count; ++i) {
            const auto c = batch->columns[i];
            CHECK(cudaMemsetAsync(c->out, 0xa5, c->len, stream));
        }
        CHECK(cudaEventRecord(batch->start, stream));
    }
    for (unsigned i = 0; i < repeats; ++i) CHECK(cudaGraphLaunch(batch->exec, stream));
    if (ms) CHECK(cudaEventRecord(batch->stop, stream));
    // The join makes every output ready, even for contexts whose own stream
    // was not used. Always validate the results of the actual graph replay.
    CHECK(cudaStreamSynchronize(stream));
    if (ms) CHECK(cudaEventElapsedTime(ms, batch->start, batch->stop));
    for (size_t i = 0; i < batch->count; ++i) {
        const int result = download(batch->columns[i], out[i]);
        if (result) return result;
    }
    return 0;
}

extern "C" int pivco_cuda_decode(Context* ctx, uint8_t* out, bool specialized) {
    const int status = launch(ctx, specialized, ctx->stream);
    return status ? status : download(ctx, out);
}

extern "C" int pivco_cuda_time_graph(Context* ctx, bool specialized, uint32_t repeats,
                                     uint8_t* out, float* ms) {
    const int status = time_graph(ctx->stream, ctx->out, ctx->len, repeats,
                                 [&]() { return launch(ctx, specialized, ctx->stream); }, ms);
    // Read back the output of the timed graph itself, without running another decoder.
    return status ? status : download(ctx, out);
}

#ifdef PIVCO_ORACLE
extern "C" int pivco_cuda_uuid(uint8_t* uuid) {
    int device = 0;
    cudaDeviceProp properties{};
    CHECK(cudaGetDevice(&device));
    CHECK(cudaGetDeviceProperties(&properties, device));
    static_assert(sizeof(properties.uuid.bytes) == 16);
    std::copy_n(properties.uuid.bytes, 16, uuid);
    return 0;
}
#endif

extern "C" void pivco_cuda_destroy(Context* ctx) { delete ctx; }
extern "C" const char* pivco_cuda_error(int status) {
    return status == -1 ? "corrupt PIVCO framing, bitmap population, sparse indices or rANS stream"
                        : cudaGetErrorString(cudaError_t(status));
}
