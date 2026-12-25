// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
#include <metal_stdlib>
using namespace metal;

struct Node { uint kind, n, src, aux, left, right, rank, expected_right; };
struct Tile { uint root, pos, out, n; };
static_assert(sizeof(Node) == 32 && sizeof(Tile) == 16, "Pivco descriptor ABI");

kernel void check_abi(device const Node* node [[buffer(0)]],
                      device uint* output [[buffer(1)]]) {
    output[0] = node->kind; output[1] = node->n;
    output[2] = node->src; output[3] = node->aux;
    output[4] = node->left; output[5] = node->right;
    output[6] = node->rank; output[7] = node->expected_right;
    device const Tile* tile = reinterpret_cast<device const Tile*>(node + 1);
    output[8] = tile->root; output[9] = tile->pos;
    output[10] = tile->out; output[11] = tile->n;
}
