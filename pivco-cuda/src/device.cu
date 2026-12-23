// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

#include <cuda_runtime.h>
#include <cuda/atomic>

#include <cstdint>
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

// One warp per bitmap: all lanes follow the same entropy stream. Renormalization offsets
// are a ballot + popcount, exactly matching the wire's 32 interleaved rANS states.
__global__ void prepare(const Node* nodes, const uint32_t* jobs, uint32_t njobs,
                        const uint8_t* wire, const uint32_t* tables,
                        uint64_t* packed_ranks, uint32_t* error) {
    const uint32_t job = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (job >= njobs) return;
    const uint32_t lane = threadIdx.x & 31;
    const Node node = nodes[jobs[job]];
    const uint8_t* src = wire + node.src;
    __shared__ uint32_t temporary[4 * 1024];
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
        uint32_t cursor = 128;
        const uint32_t* table = tables + ((node.kind - 32) & 15) * 2048;
        auto* bytes = reinterpret_cast<uint8_t*>(dst);
        // Initialize the last word, because rANS stores only the valid bitmap bytes.
        if (lane == 0) dst[nw - 1] = 0;
        __syncwarp();
        for (uint32_t base = 0; base < nb; base += 32) {
            const uint32_t entry = table[state & 2047];
            uint32_t value = entry & 255;
            if (node.kind >= 48) value ^= 255;
            if (base + lane < nb) bytes[base + lane] = uint8_t(value);
            state = (entry >> 19) * (state >> 11) + ((entry >> 8) & 2047);
            const uint32_t mask = __ballot_sync(FULL, state < (1u << 15));
            const uint32_t consumed = 2 * __popc(mask);
            if (cursor + consumed > node.aux) { fail(error); return; }
            if (state < (1u << 15)) {
                const uint32_t offset = 2 * __popc(mask & ((1u << lane) - 1));
                state = (state << 16) | u16le(src + cursor + offset);
            }
            cursor += consumed;
        }
        if (__any_sync(FULL, state != (1u << 15)) || cursor != node.aux) fail(error);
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
            const uint32_t prev = __shfl_up_sync(FULL, scan, offset);
            if (lane >= offset) scan += prev;
        }
        if (w < nw) {
            dst[w] = value;
            packed_ranks[node.rank + w] = uint64_t(value) | (uint64_t(carry + scan - count) << 32);
        }
        carry += __shfl_sync(FULL, scan, 31);
    }
    if (lane == 0 && node.expected_right != FULL && carry != node.expected_right) fail(error);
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
                       const uint8_t* symbols, const uint64_t* ranks, uint8_t* out, uint32_t* error) {
    if (cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*error).load(cuda::memory_order_relaxed)) return;
    const Tile tile = tiles[blockIdx.x];
    for (unsigned i = threadIdx.x; i < tile.n; i += blockDim.x) {
        uint32_t ref = tile.root, pos = tile.pos + i;
        uint8_t value = 0;
        while (!step(nodes, wire, symbols, ranks, ref, pos, value, error)) {}
        out[tile.out + i] = value;
    }
}

// Native plans use one aligned load per node. Keep the population in the
// descriptor so a bad rank can never index a neighboring node's data.
static uint4 native_node(const Node& node) {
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
    uint32_t input[WORDS + 1], stream[WORDS + 1];
    #pragma unroll
    for (unsigned j = 0; j <= WORDS; ++j)
        input[j] = (j == 0 || 16 * DEPTH + shift > 32 * j) ? p[j] : 0;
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
        *reinterpret_cast<uint4*>(dst) = v;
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
    uint32_t state = u32le(src + 4 * lane), cursor = 128, ones = 0;
    if (__any_sync(FULL, state < (1u << 15))) { fail(error); return; }
    const uint32_t* table = tables + ((node.kind - 32) & 15) * 2048;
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
        state = (entry >> 19) * (state >> 11) + ((entry >> 8) & 2047);
        const uint32_t mask = __ballot_sync(FULL, state < (1u << 15));
        const uint32_t consumed = 2 * __popc(mask);
        if (cursor + consumed > node.aux) { fail(error); return; }
        if (state < (1u << 15)) {
            const uint32_t offset = 2 * __popc(mask & ((1u << lane) - 1));
            state = (state << 16) | u16le(src + cursor + offset);
        }
        cursor += consumed;
    }
    if (__any_sync(FULL, state != (1u << 15)) || cursor != node.aux) fail(error);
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
                const uint32_t bits = u16le(wire + root.x + i / 8);
                const uint32_t left = uint8_t(root.y) * 0x01010101u;
                const uint32_t right = uint8_t(root.z) * 0x01010101u;
                v = make_uint4(expand_binary4(bits & 15, left, right),
                               expand_binary4((bits >> 4) & 15, left, right),
                               expand_binary4((bits >> 8) & 15, left, right),
                               expand_binary4(bits >> 12, left, right));
                break;
            }
#define FLAT(D) case D: v = decode_flat16<D>(wire, root.x, i, symbols + root.y); break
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

__global__ void decode_native(const uint4* __restrict__ nodes, const Tile* __restrict__ tiles,
                              const uint8_t* __restrict__ wire, const uint8_t* __restrict__ symbols,
                              const uint64_t* __restrict__ ranks, uint8_t* __restrict__ out,
                              uint32_t* error) {
    const Tile tile = tiles[blockIdx.x];
    if (cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*error).load(cuda::memory_order_relaxed)) return;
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
                if (threadIdx.x * 4 < tile.n)
                    reinterpret_cast<uint32_t*>(dst)[threadIdx.x] =
                        reinterpret_cast<const uint32_t*>(src)[threadIdx.x];
            } else {
                for (uint32_t i = threadIdx.x; i < tile.n; i += blockDim.x) dst[i] = src[i];
            }
            return;
        }
    }
    // Consecutive lanes follow consecutive positions, sharing rank words.
    for (uint32_t i = threadIdx.x; i < tile.n; i += blockDim.x) {
        uint32_t ref = tile.root, pos = tile.pos + i;
        while (!(ref & LEAF)) {
            const uint4 node = __ldg(nodes + ref);
            if (pos >= (node.w & 65535)) { fail(error); return; }
            const uint32_t kind = node.w >> 16;
            if (kind == 16) {
                const uint64_t entry = __ldg(ranks + node.x + pos / 32);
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
        out[tile.out + i] = uint8_t(ref);
    }
}

struct Context {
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
    Node* nodes = nullptr;
    Tile* tiles = nullptr;
    uint32_t *jobs = nullptr, *tables = nullptr, *error = nullptr;
    uint8_t *wire = nullptr, *symbols = nullptr, *out = nullptr;
    uint64_t* packed_ranks = nullptr;
    uint32_t ntiles = 0, njobs = 0;
    size_t len = 0;
    ~Context() {
        if (stream) cudaStreamDestroy(stream);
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
    // Direct unpackers handle all tiles of a block in one CTA.
    // General traversal retains the original list.
    std::unique_ptr<Tile[]> fast(new (std::nothrow) Tile[ntiles]);
    if (!fast) return int(cudaErrorMemoryAllocation);
    std::unique_ptr<uint2[]> rans(new (std::nothrow) uint2[njobs]);
    std::unique_ptr<uint2[]> sparse(new (std::nothrow) uint2[njobs]);
    std::unique_ptr<uint32_t[]> other(new (std::nothrow) uint32_t[njobs]);
    std::unique_ptr<bool[]> direct(new (std::nothrow) bool[nnodes]());
    if (!rans || !sparse || !other || !direct) return int(cudaErrorMemoryAllocation);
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
        }
        if (!(tile.root & LEAF) && packed_root(nodes[tile.root])) {
            if (tile.pos) continue;
            tile.n = nodes[tile.root].n;
        }
        fast[ctx->nfast++] = tile;
    }
    for (size_t i = 0; i < njobs; ++i)
        if (!direct[jobs[i]]) other[ctx->nother++] = jobs[i];
#ifdef PIVCO_COST
    for (size_t i = 0; i < njobs; ++i)
        ctx->rank_words += (nodes[jobs[i]].n + 31) / 32;
    for (size_t i = 0; i < ctx->nother; ++i)
        ctx->fast_words += (nodes[other[i]].n + 31) / 32;
#endif
    if (ctx->nrans) CHECK(upload(ctx->rans, rans.get(), ctx->nrans));
    if (ctx->nsparse) CHECK(upload(ctx->sparse, sparse.get(), ctx->nsparse));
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
    CHECK(allocate(ctx->out, len));
    CHECK(allocate(ctx->error, 1));
    // cudaMemcpy and cudaMemset above use the default stream. The decoder
    // runs on an independent nonblocking stream after construction.
    CHECK(cudaStreamSynchronize(nullptr));
    return 0;
}

#ifdef PIVCO_COST
// Mirror launch() below. Include the reset and count each rank word once.
extern "C" void pivco_cuda_work(const Context* ctx, bool specialized, uint64_t* work) {
    work[0] = 1 + (specialized
        ? bool(ctx->nrans) + bool(ctx->nsparse) + bool(ctx->nother) + bool(ctx->nfast)
        : bool(ctx->njobs) + bool(ctx->ntiles));
    work[1] = specialized ? ctx->fast_words : ctx->rank_words;
}
#endif

static int launch(Context* ctx, bool specialized) {
    CHECK(cudaMemsetAsync(ctx->error, 0, sizeof(uint32_t), ctx->stream));
    if (specialized && ctx->nrans)
        decode_binary_rans<<<(ctx->nrans + 3) / 4, 128, 0, ctx->stream>>>(
            ctx->nodes, ctx->rans, ctx->nrans, ctx->wire, ctx->tables, ctx->out, ctx->error);
    if (specialized && ctx->nsparse)
        decode_binary_sparse<<<ctx->nsparse, 256, 0, ctx->stream>>>(
            ctx->nodes, ctx->sparse, ctx->wire, ctx->out, ctx->error);
    const auto count = specialized ? ctx->nother : ctx->njobs;
    const auto jobs = specialized ? ctx->other : ctx->jobs;
    if (count) prepare<<<(count + 3) / 4, 128, 0, ctx->stream>>>(
        ctx->nodes, jobs, count, ctx->wire, ctx->tables, ctx->packed_ranks, ctx->error);
    if (specialized && ctx->nfast) decode_native<<<ctx->nfast, 256, 0, ctx->stream>>>(
        ctx->compact, ctx->fast_tiles, ctx->wire, ctx->symbols, ctx->packed_ranks, ctx->out, ctx->error);
    else if (!specialized && ctx->ntiles) decode<<<ctx->ntiles, 256, 0, ctx->stream>>>(
        ctx->nodes, ctx->tiles, ctx->wire, ctx->symbols, ctx->packed_ranks, ctx->out, ctx->error);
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

extern "C" int pivco_cuda_decode(Context* ctx, uint8_t* out, bool specialized) {
    const int status = launch(ctx, specialized);
    return status ? status : download(ctx, out);
}

extern "C" int pivco_cuda_time_graph(Context* ctx, bool specialized, uint32_t repeats,
                                     uint8_t* out, float* ms) {
    const int status = time_graph(ctx->stream, ctx->out, ctx->len, repeats,
                                 [&]() { return launch(ctx, specialized); }, ms);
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
    return status == -1 ? "corrupt PIVCO bitmap (population, sparse indices, or rANS state/words)"
                        : cudaGetErrorString(cudaError_t(status));
}
