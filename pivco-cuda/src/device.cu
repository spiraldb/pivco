// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

#include <cuda_runtime.h>
#include <cuda/atomic>

#include <cstdint>
#include <algorithm>
#include <new>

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

struct Context {
    cudaStream_t stream = nullptr;
    Node* nodes = nullptr;
    Tile* tiles = nullptr;
    uint32_t *jobs = nullptr, *tables = nullptr, *error = nullptr;
    uint8_t *wire = nullptr, *symbols = nullptr, *out = nullptr;
    uint64_t* packed_ranks = nullptr;
    uint32_t ntiles = 0, njobs = 0;
#ifdef PIVCO_COST
    uint64_t rank_words = 0;
#endif
    size_t len = 0;
    ~Context() {
        if (stream) cudaStreamDestroy(stream);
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
#ifdef PIVCO_COST
    ctx->rank_words = words;
#endif
    CHECK(cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking));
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
extern "C" void pivco_cuda_work(const Context* ctx, uint64_t* work) {
    work[0] = 1 + bool(ctx->njobs) + bool(ctx->ntiles);
    work[1] = ctx->rank_words;
}
#endif

static int launch(Context* ctx) {
    CHECK(cudaMemsetAsync(ctx->error, 0, sizeof(uint32_t), ctx->stream));
    if (ctx->njobs) prepare<<<(ctx->njobs + 3) / 4, 128, 0, ctx->stream>>>(
        ctx->nodes, ctx->jobs, ctx->njobs, ctx->wire, ctx->tables, ctx->packed_ranks, ctx->error);
    if (ctx->ntiles) decode<<<ctx->ntiles, 256, 0, ctx->stream>>>(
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

extern "C" int pivco_cuda_decode(Context* ctx, uint8_t* out) {
    const int status = launch(ctx);
    return status ? status : download(ctx, out);
}

extern "C" int pivco_cuda_time_graph(Context* ctx, uint32_t repeats,
                                     uint8_t* out, float* ms) {
    const int status = time_graph(ctx->stream, ctx->out, ctx->len, repeats,
                                 [&]() { return launch(ctx); }, ms);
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
