// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <vector>

// Capture complete decodes, then time one graph replay. This removes CPU launch starvation
// between short operations. Setup and capture are outside the CUDA events. Poison output
// before recording start so the caller's subsequent untimed readback detects missing work.
template<class Launch>
int time_graph(cudaStream_t stream, void* output, size_t bytes, unsigned repeats,
               Launch launch, float* ms) {
    struct Resources {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        cudaEvent_t start = nullptr, stop = nullptr;
        ~Resources() {
            if (exec) cudaGraphExecDestroy(exec);
            if (graph) cudaGraphDestroy(graph);
            if (start) cudaEventDestroy(start);
            if (stop) cudaEventDestroy(stop);
        }
    } r;
    auto status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (status != cudaSuccess) return int(status);
    int result = 0;
    for (unsigned i = 0; i < repeats && !result; ++i) result = launch();
    status = cudaStreamEndCapture(stream, &r.graph);
    if (result) return result;
    if (status != cudaSuccess) return int(status);
    if ((status = cudaGraphInstantiate(&r.exec, r.graph, 0)) != cudaSuccess) return int(status);
    if ((status = cudaGraphLaunch(r.exec, stream)) != cudaSuccess) return int(status);
    if ((status = cudaStreamSynchronize(stream)) != cudaSuccess) return int(status);
    if ((status = cudaEventCreate(&r.start)) != cudaSuccess) return int(status);
    if ((status = cudaEventCreate(&r.stop)) != cudaSuccess) return int(status);
    if (bytes && (status = cudaMemsetAsync(output, 0xa5, bytes, stream)) != cudaSuccess) return int(status);
    if ((status = cudaEventRecord(r.start, stream)) != cudaSuccess) return int(status);
    if ((status = cudaGraphLaunch(r.exec, stream)) != cudaSuccess) return int(status);
    if ((status = cudaEventRecord(r.stop, stream)) != cudaSuccess) return int(status);
    if ((status = cudaEventSynchronize(r.stop)) != cudaSuccess) return int(status);
    return int(cudaEventElapsedTime(ms, r.start, r.stop));
}
