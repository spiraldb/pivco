// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>

__global__ void probe() {}

extern "C" int pivco_cuda_probe() {
    probe<<<1, 1>>>();
    auto status = cudaGetLastError();
    return status == cudaSuccess ? cudaDeviceSynchronize() : status;
}
