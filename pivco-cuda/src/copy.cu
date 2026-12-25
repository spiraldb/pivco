// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

// A plain device-to-device copy, timed like a decode. It gives the memory bandwidth that
// decode throughput is compared against, and shares no code with the decoder but the timer.

#include "timing.cuh"
#include <cstdint>

namespace {
__global__ void copy_vectors(const uint4* src, uint4* dst, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = src[i];
}

struct Buffers {
    uint4 *src = nullptr, *dst = nullptr;
    cudaStream_t stream = nullptr;
    ~Buffers() {
        if (src) cudaFree(src);
        if (dst) cudaFree(dst);
        if (stream) cudaStreamDestroy(stream);
    }
};
} // namespace

extern "C" int pivco_cuda_copy(const uint32_t* input, uint32_t* output, unsigned count,
                               unsigned repeats, float* ms) {
    if (!count || !repeats) return cudaErrorInvalidValue;
    const size_t bytes = sizeof(uint4) * count;
    Buffers b;
    auto status = cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking);
    if (status != cudaSuccess) return status;
    if ((status = cudaMalloc(&b.src, bytes)) != cudaSuccess) return status;
    if ((status = cudaMalloc(&b.dst, bytes)) != cudaSuccess) return status;
    if ((status = cudaMemcpy(b.src, input, bytes, cudaMemcpyHostToDevice)) != cudaSuccess)
        return status;
    if ((status = cudaStreamSynchronize(nullptr)) != cudaSuccess) return status;
    const int result = time_graph(b.stream, b.dst, bytes, repeats, [&]() {
        copy_vectors<<<1 + (count - 1) / 256, 256, 0, b.stream>>>(b.src, b.dst, count);
        return int(cudaGetLastError());
    }, ms);
    if (result) return result;
    return cudaMemcpy(output, b.dst, bytes, cudaMemcpyDeviceToHost);
}
