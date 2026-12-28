// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
#include <metal_stdlib>
using namespace metal;

struct Node { uint kind, n, src, aux, left, right, rank, expected_right; };
struct Tile { uint root, pos, out, n; };
static_assert(sizeof(Node) == 32 && sizeof(Tile) == 16, "Pivco descriptor ABI");

struct Probe { Node node; Tile tile; };
static_assert(sizeof(Probe) == 48, "Pivco probe ABI");

kernel void check_abi(device const Probe& p [[buffer(0)]],
                      device uint4* output [[buffer(1)]]) {
    output[0] = uint4(p.node.kind, p.node.n, p.node.src, p.node.aux);
    output[1] = uint4(p.node.left, p.node.right, p.node.rank, p.node.expected_right);
    output[2] = uint4(p.tile.root, p.tile.pos, p.tile.out, p.tile.n);
}

struct Counts { uint nodes, jobs, tiles, wire, symbols, words, output, expanded; };
constant uint LEAF = 1u << 31;
constant uint FULL = 0xffffffffu;
inline bool fits(uint offset, uint length, uint bound) {
    return offset <= bound && length <= bound - offset;
}
inline uint u16le(device const uchar* p) { return uint(p[0]) | (uint(p[1]) << 8); }
inline uint u32le(device const uchar* p) { return u16le(p) | (u16le(p + 2) << 16); }
inline void fail(device atomic_uint* error) { atomic_store_explicit(error, 1u, memory_order_relaxed); }

// Exclusive ranks are bounded by the block length (at most 32768). Accumulate
// in uint and narrow only when storing the rank arena.
// One thread owns a complete bitmap. Advance all 32 wire
// states even in a partial stripe, consuming refill words in lane order.
kernel void prepare(device const Node* nodes [[buffer(2)]],
                    device const uint* jobs [[buffer(3)]],
                    device const uchar* wire [[buffer(0)]],
                    device const uint* tables [[buffer(5)]],
                    device uint* bitmap [[buffer(6)]],
                    device ushort* ranks [[buffer(7)]],
                    device atomic_uint* error [[buffer(9)]],
                    constant Counts& c [[buffer(11)]],
                    uint job [[thread_position_in_grid]]) {
    if (job >= c.jobs) return;
    if (jobs[job] >= c.nodes) { fail(error); return; }
    const Node n = nodes[jobs[job]];
    const uint nw = (n.n + 31) / 32, nb = (n.n + 7) / 8;
    if (!n.n || n.n > 32768 || !fits(n.rank, nw, c.words)) { fail(error); return; }
    if (n.kind == 16) {
        if (!fits(n.src, nb, c.wire)) { fail(error); return; }
        uint total = 0;
        for (uint w = 0; w < nw; ++w) {
            ranks[n.rank + w] = ushort(total);
            uint bits = u32le(wire + n.src + 4 * w);
            if (w + 1 == nw && (n.n & 31)) bits &= (1u << (n.n & 31)) - 1;
            total += popcount(bits);
        }
        if (n.expected_right != FULL && total != n.expected_right) fail(error);
        return;
    }
    if (!fits(n.rank, nw, c.expanded)) { fail(error); return; }
    device uint* dst = bitmap + n.rank;
    for (uint w = 0; w < nw; ++w) dst[w] = 0;
    if (n.kind == 17 || n.kind == 18) {
        if (n.aux > n.n || !fits(n.src, n.aux * 2, c.wire)) { fail(error); return; }
        uint previous = 0;
        for (uint i = 0; i < n.aux; ++i) {
            const uint pos = u16le(wire + n.src + 2 * i);
            if (pos >= n.n || (i && pos <= previous)) { fail(error); return; }
            previous = pos;
            dst[pos / 32] |= 1u << (pos % 32);
        }
        if (n.kind == 18) for (uint w = 0; w < nw; ++w) dst[w] = ~dst[w];
    } else if (n.kind >= 32 && n.kind < 64) {
        if (n.aux < 128 || !fits(n.src, n.aux, c.wire)) { fail(error); return; }
        device const uchar* src = wire + n.src;
        device const uint* table = tables + (n.kind % 16) * 2048;
        uint states[32], cursor = 128;
        for (uint lane = 0; lane < 32; ++lane) {
            states[lane] = u32le(src + lane * 4);
            if (states[lane] < (1u << 15)) { fail(error); return; }
        }
        for (uint base = 0; base < nb; base += 32) {
            for (uint lane = 0; lane < 32; ++lane) {
                uint state = states[lane];
                const uint entry = table[state & 2047];
                uint byte = entry & 255;
                if (n.kind >= 48) byte ^= 255;
                const uint b = base + lane;
                if (b < nb) dst[b / 4] |= byte << ((b % 4) * 8);
                state = (entry >> 19) * (state >> 11) + ((entry >> 8) & 2047);
                if (state < (1u << 15)) {
                    if (!fits(cursor, 2, n.aux)) { fail(error); return; }
                    state = (state << 16) | u16le(src + cursor);
                    cursor += 2;
                }
                states[lane] = state;
            }
        }
        for (uint lane = 0; lane < 32; ++lane)
            if (states[lane] != (1u << 15)) { fail(error); return; }
        if (cursor != n.aux) { fail(error); return; }
    } else { fail(error); return; }
    if (n.n % 32) dst[nw - 1] &= (1u << (n.n % 32)) - 1;
    uint total = 0;
    for (uint w = 0; w < nw; ++w) {
        ranks[n.rank + w] = ushort(total);
        total += popcount(dst[w]);
    }
    if (n.expected_right != FULL && total != n.expected_right) fail(error);
}

inline bool value_at(device const Node* nodes, device const uchar* wire,
                     device const uchar* symbols, device const uint* bitmap,
                     device const ushort* ranks,
                     constant Counts& c, uint ref, uint pos, thread uchar& value) {
    for (uint steps = 0; steps <= c.nodes; ++steps) {
        if (ref & LEAF) { value = uchar(ref); return true; }
        if (ref >= c.nodes) return false;
        const Node n = nodes[ref];
        if (pos >= n.n || n.n > 32768) return false;
        if (n.kind == 0) { value = uchar(n.left); return true; }
        if (n.kind == 9) {
            if (!fits(n.src, n.n, c.wire)) return false;
            value = wire[n.src + pos]; return true;
        }
        const bool vertical = n.kind >= 130 && n.kind <= 135;
        if ((n.kind >= 2 && n.kind <= 8) || vertical) {
            const uint d = vertical ? n.kind - 128 : n.kind;
            if (!fits(n.src, (n.n * d + 7) / 8, c.wire) ||
                !fits(n.aux, 1u << d, c.symbols)) return false;
            uint byte = pos * d / 8, shift = pos * d % 8, stride = 1;
            if (vertical) {
                const uint rows = d == 4 ? 2 : ((d == 2 || d == 6) ? 4 : 8);
                const uint tile = 64 * rows, begin = pos / tile * tile;
                if (begin + tile <= n.n) {
                    const uint bit = (pos % tile / 64) * d;
                    byte = begin * d / 8 + bit / 8 * 64 + pos % 64;
                    shift = bit % 8; stride = 64;
                }
            }
            uint code = uint(wire[n.src + byte]) >> shift;
            if (shift + d > 8) code |= uint(wire[n.src + byte + stride]) << (8 - shift);
            value = symbols[n.aux + (code & ((1u << d) - 1))]; return true;
        }
        if (n.kind == 64) { ref = n.left; continue; }
        if (n.kind != 16 && n.kind != 17 && n.kind != 18 &&
            !(n.kind >= 32 && n.kind < 64)) return false;
        if (n.kind == 16 && (n.left & n.right & LEAF)) {
            if (!fits(n.src, (n.n + 7) / 8, c.wire)) return false;
            value = uchar((wire[n.src + pos / 8] >> (pos % 8)) & 1 ? n.right : n.left);
            return true;
        }
        if (!fits(n.rank, (n.n + 31) / 32, c.words)) return false;
        if (n.kind == 16) {
            if (!fits(n.src, (n.n + 7) / 8, c.wire)) return false;
        } else if (!fits(n.rank, (n.n + 31) / 32, c.expanded)) return false;
        const uint w = n.rank + pos / 32;
        const uint word = n.kind == 16 ? u32le(wire + n.src + 4 * (pos / 32)) : bitmap[w];
        const uint2 entry = uint2(word, ranks[w]);
        const uint bit = (entry.x >> (pos % 32)) & 1;
        const uint before = entry.y + popcount(entry.x & ((1u << (pos % 32)) - 1));
        if (before > pos) return false;
        pos = bit ? before : pos - before;
        ref = bit ? n.right : n.left;
    }
    return false;
}

kernel void decode(device const Node* nodes [[buffer(2)]],
                   device const Tile* tiles [[buffer(4)]],
                   device const uchar* wire [[buffer(0)]],
                   device const uchar* symbols [[buffer(1)]],
                   device const uint* bitmap [[buffer(6)]],
                   device const ushort* ranks [[buffer(7)]],
                   device atomic_uint* error [[buffer(9)]],
                   constant Counts& c [[buffer(11)]],
                   device uchar* output [[buffer(8)]],
                   uint group [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_threadgroup]],
                   uint width [[threads_per_threadgroup]]) {
    if (atomic_load_explicit(error, memory_order_relaxed) || group >= c.tiles) return;
    const Tile tile = tiles[group];
    if (tile.n > 1024 || !fits(tile.out, tile.n, c.output) ||
        !fits(tile.pos, tile.n, 32768)) { fail(error); return; }
    for (uint i = lane; i < tile.n; i += width) {
        uchar value = 0;
        if (!value_at(nodes, wire, symbols, bitmap, ranks, c, tile.root, tile.pos + i, value)) {
            fail(error); return;
        }
        output[tile.out + i] = value;
    }
}
