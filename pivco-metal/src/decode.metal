// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
#include <metal_stdlib>
using namespace metal;

struct Node { uint kind, n, src, aux, left, right, rank, expected_right; };
struct Tile { uint root, pos, out, n; };
static_assert(sizeof(Node) == 32 && sizeof(Tile) == 16, "Pivco descriptor ABI");

// One descriptor per shallow block. All four terminal addresses and both
// branch descriptors are independent of the root's bitmap and ranks.
struct Branch { uint src, rank; };
struct Merge {
    uint src, rank, kind, raw_children;
    Branch left, right;
    uint4 ll, lr, rl, rr;
};
static_assert(sizeof(Merge) == 96, "Pivco shallow merge ABI");

struct Probe { Node node; Tile tile; Merge merge; };
static_assert(sizeof(Probe) == 144, "Pivco probe ABI");

kernel void check_abi(device const Probe& p [[buffer(0)]],
                      device uint4* output [[buffer(1)]]) {
    output[0] = uint4(p.node.kind, p.node.n, p.node.src, p.node.aux);
    output[1] = uint4(p.node.left, p.node.right, p.node.rank, p.node.expected_right);
    output[2] = uint4(p.tile.root, p.tile.pos, p.tile.out, p.tile.n);
    output[3] = uint4(p.merge.src, p.merge.rank, p.merge.kind, p.merge.raw_children);
    output[4] = uint4(p.merge.left.src, p.merge.left.rank, p.merge.right.src, p.merge.right.rank);
    output[5] = p.merge.ll;
    output[6] = p.merge.lr;
    output[7] = p.merge.rl;
    output[8] = p.merge.rr;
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

// Exclusive ranks are bounded by the block length (at most 32768). Both
// paths accumulate in uint and narrow only when storing the rank arena.
// Scalar reference: one thread owns a complete bitmap. Advance all 32 wire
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
    // A device plan has no index list. Each node owns its rank offset,
    // with FULL marking nodes that need no bitmap work.
    if (job >= (c.jobs ? c.jobs : c.nodes)) return;
    const uint index = c.jobs ? jobs[job] : job;
    if (index >= c.nodes) { fail(error); return; }
    if (!c.jobs && nodes[index].rank == FULL) return;
    const Node n = nodes[index];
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

inline Tile planned_tile(device const Tile* runs, uint count, uint tile);

kernel void decode(device const Node* nodes [[buffer(2)]],
                   device const Tile* tiles [[buffer(4)]],
                   device const uchar* wire [[buffer(0)]],
                   device const uchar* symbols [[buffer(1)]],
                   device const uint* bitmap [[buffer(6)]],
                   device const ushort* ranks [[buffer(7)]],
                   device atomic_uint* error [[buffer(9)]],
                   constant Counts& c [[buffer(11)]],
                   device uchar* output [[buffer(8)]],
                   constant uint& blocks [[buffer(15)]],
                   uint group [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_threadgroup]],
                   uint width [[threads_per_threadgroup]]) {
    if (atomic_load_explicit(error, memory_order_relaxed) || group >= c.tiles) return;
    const Tile tile = blocks ? planned_tile(tiles, blocks, group) : tiles[group];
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

// SIMD-group decoder. Uses the same descriptors and bindings as the reference.
// Byte alignment is sufficient even for a flat stream following a bitmap.
// The host appends 16 guard bytes to allow widened loads at the end.
inline uint read32(device const uchar *p) {
    return as_type<uint>(uchar4(*reinterpret_cast<device const packed_uchar4 *>(p)));
}

inline uint read16(device const uchar *p) {
    return uint(p[0]) | (uint(p[1]) << 8);
}

// Each lane holds two consecutive renormalization words.
inline uint window(device const uchar *src, uint cursor, uint len, uint lane) {
    uint offset = cursor + 4 * lane;
    return offset < len ? read32(src + offset) : 0u;
}

// Preparation and traversal must agree on the rank layout. Short
// queues keep a dense table to minimize work per random access.
constant bool paired_ranks [[function_constant(0)]];

// One SIMD group owns all 32 interleaved states. No other group consumes
// the bitmap or its ranks until the second dispatch.
inline void prepare_node(Node node, uint lane, device const uchar* body,
        device const uint* tables, device uint* bitmap, device ushort* ranks,
        device atomic_uint* error, constant Counts& c, threadgroup uint* scratch) {
    uint nw = (node.n + 31) / 32;
    // Largest block is 32768 bits. A final rANS stripe rounds up to 32 bytes.

    device const uchar *src = body + node.src;
    if (node.kind == 17 || node.kind == 18) {
        for (uint w = lane; w < ((nw + 3) & ~3u); w += 32) scratch[w] = 0;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < node.aux; i += 32) {
            uint pos = read16(src + 2 * i);
            if (pos >= node.n || (i && pos <= read16(src + 2 * i - 2))) {
                fail(error);
            } else {
                threadgroup atomic_uint *words = reinterpret_cast<threadgroup atomic_uint *>(scratch);
                atomic_fetch_or_explicit(words + pos / 32, 1u << (pos & 31), memory_order_relaxed);
            }
        }
    } else if (node.kind >= 32) {
        if (node.src > c.wire || node.aux > c.wire - node.src || node.aux < 128) {
            fail(error);
            return;
        }
        uint state = read32(src + 4 * lane);
        const uint lower = 1u << 15;
        if (simd_any(state < lower)) {
            fail(error);
            return;
        }
        device const uint *table = tables + (node.kind & 15) * 2048;
        threadgroup uchar *bytes = reinterpret_cast<threadgroup uchar *>(scratch);
        uint cursor = 128, boundary = 256;
        uint current = window(src, cursor, node.aux, lane);
        uint next = window(src, boundary, node.aux, lane);
        const uint earlier = (1u << lane) - 1;
        const uint flip = node.kind >= 48 ? 255u : 0u;
        uint entry = table[state & 2047];
        for (uint base = 0; base < node.n; base += 256) {
            const uchar value = uchar(entry ^ flip);
            state = (entry >> 19) * (state >> 11) + ((entry >> 8) & 2047);
            uint needs = uint(ulong(simd_ballot(state < lower)));
            // A stripe consumes at most half a window, so a lane that
            // supplied both its words can now supply the next window.
            uint start = cursor & 127;
            uint word = start / 2 + popcount(needs & earlier);
            uint pair = simd_shuffle(4 * lane < (start & 124) ? next : current, (word / 2) & 31);
            uint refill = (pair >> (16 * (word & 1))) & 65535;
            if (state < lower) state = (state << 16) | refill;
            // Issue the next lookup before storing this stripe and advancing the window.
            entry = table[state & 2047];
            bytes[base / 8 + lane] = value;
            cursor += 2 * popcount(needs);
            if (cursor >= boundary) {
                current = next;
                boundary += 128;
                next = window(src, boundary, node.aux, lane);
            }
        }
        if (simd_any(state != lower) || cursor != node.aux) fail(error);
    }
    // Only expanded maps exchange data through scratch. Raw words go
    // straight from the wire into the lane's prefix calculation.
    if (node.kind != 16) simdgroup_barrier(mem_flags::mem_threadgroup);

    // Each SIMD prefix covers 4096 bits. Packed vectors tolerate an
    // arbitrary byte offset in the payload and a word offset in each arena.
    uint carry = 0;
    for (uint base = 0; base < nw; base += 128) {
        uint w = base + 4 * lane;
        uint4 bits = 0;
        if (w < nw) {
            if (node.kind == 16) {
                device const uchar *in = src + 4 * w;
                bits = uint4(read32(in), read32(in + 4), read32(in + 8), read32(in + 12));
            } else {
                bits = uint4(*reinterpret_cast<threadgroup packed_uint4 *>(scratch + w));
                if (node.kind == 18) bits = ~bits;
            }
            if (w + 4 >= nw && (node.n & 127)) {
                uint4 valid = uint4(clamp(int4(int(node.n - 32 * w)) - int4(0, 32, 64, 96), 0, 32));
                bits &= select(uint4(0), uint4(0xffffffffu) >> ((32 - valid) & 31), valid != 0);
            }
        }
        uint4 counts = popcount(bits);
        uint4 local = uint4(0, counts.x, counts.x + counts.y, counts.x + counts.y + counts.z);
        uint total = local.w + counts.w;
        uint before = carry + simd_prefix_exclusive_sum(total);
        // The scalar reference uses the full rank arena. The SIMD path
        // keeps each node's base but stores one rank per 64 input bits.
        uint4 scan = before + local;
        if (w + 4 <= nw) {
            if (node.kind != 16)
                *reinterpret_cast<device packed_uint4 *>(bitmap + node.rank + w) = packed_uint4(bits);
            if (paired_ranks) {
                *reinterpret_cast<device packed_ushort2 *>(ranks + node.rank + w / 2) =
                    packed_ushort2(ushort2(scan.xz));
            } else {
                *reinterpret_cast<device packed_ushort4 *>(ranks + node.rank + w) =
                    packed_ushort4(ushort4(scan));
            }
        } else {
            for (uint i = 0; w + i < nw; ++i) {
                if (node.kind != 16) bitmap[node.rank + w + i] = bits[i];
                if (!paired_ranks) ranks[node.rank + w + i] = ushort(scan[i]);
                else if (i % 2 == 0) ranks[node.rank + (w + i) / 2] = ushort(scan[i]);
            }
        }
        carry = simd_shuffle(before + total, 31);
    }
    if (!lane && node.expected_right != 0xffffffffu && carry != node.expected_right) fail(error);
}

kernel void prepare_simd(
    device const uchar *body [[buffer(0)]],
    device const Node *nodes [[buffer(2)]],
    device const uint *jobs [[buffer(3)]],
    device const uint *tables [[buffer(5)]],
    device uint *bitmap [[buffer(6)]],
    device ushort *ranks [[buffer(7)]],
    device atomic_uint *error [[buffer(9)]],
    constant Counts &c [[buffer(11)]],
    uint job [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint index = c.jobs ? jobs[job] : job;
    if (!c.jobs && nodes[index].rank == FULL) return;
    Node node = nodes[index];
    threadgroup uint scratch[1024];
    prepare_node(node, lane, body, tables, bitmap, ranks, error, c, scratch);
}

constant uint ONES4 = 0x11111111u;
constant uint ONES8 = 0x01010101u;

// Low word of (hi:lo) >> s, for s in 0..31. Widen before shifting so s == 0 is defined.
static inline uint funnel(uint lo, uint hi, uint s) {
    return uint(((ulong(hi) << 32) | lo) >> s);
}

// Two byte-aligned words and at most one extra byte for a bit offset
// in 0..7. The 16-byte guard covers reads past the last packed code.
static inline uint2 load64(device const uint* wire, uint at, uint bit) {
    device const uchar* p = reinterpret_cast<device const uchar*>(wire) + at;
    const uint x = read32(p), y = read32(p + 4);
    return uint2(funnel(x, y, bit), funnel(y, p[8], bit));
}

// Tile decode
//
// Each step routes eight consecutive output bytes per thread. At every node, the
// outputs routed there occupy one contiguous run of child positions. A segment
// is that run plus a mask of the outputs it feeds, one flag per nibble.
// ---------------------------------------------------------------------------

struct Segment {
    uint ref, pos, mask;
};

struct Context {
    device const uint* wire;
    device const uchar* symbols;
    device const Node* nodes;
    device const uint* bitmap;
    device const ushort* ranks;
};

struct Gather {
    uint2 bytes;   // Bytes already resolved to literal symbols.
    uint4 lo, hi;  // Symbol addresses for outputs in flat groups.
    uint flat;     // Outputs which still need a symbol lookup.
};

// Eight packed bits to one flag per nibble.
static inline uint spread(uint b) {
    b &= 255;
    b = (b | (b << 12)) & 0x000f000fu;
    b = (b | (b << 6)) & 0x03030303u;
    return (b | (b << 3)) & ONES4;
}

// One flag per nibble to one flag per byte.
static inline uint2 byte_flags(uint m) {
    uint2 x = uint2(m & 0xffffu, m >> 16);
    x = (x | (x << 8)) & 0x00110011u;
    return (x | (x << 4)) & ONES8;
}

// Deposit consecutive bits into the flagged nibbles of mask. The product holds
// exclusive ranks, whose three bits drive a nibble-parallel 8:1 multiplexer.
static inline uint route(uint mask, uint bits) {
    const uint rank = mask * 0x11111110u;
    // Broadcast the low four bits only into active nibbles. Toggle
    // to the high half where the exclusive rank is at least four.
    const uint diff = (bits ^ (bits >> 4)) & 15;
    uint v = (bits & 15) * mask ^ (((rank >> 2) & mask) * diff);
    const uint pairs = rank & 0x22222222u;
    v ^= (v ^ (v >> 2)) & (pairs | (pairs >> 1));
    v ^= (v ^ (v >> 1)) & rank;
    return v & mask;
}

static inline bool is_split(uint kind) { return kind >= 16 && kind < 64; }
// Eight horizontal codes, four per word. For widths up to seven,
// the initial bit offset plus eight codes occupies at most 7 + 56 bits.
// Eight-bit codes always start at bit zero. Both groups fit in one load pair.
static inline uint2 packed_codes(thread const Context& c, uint src, uint d, uint pos) {
    const uint bit = pos * d;
    device const uchar* p = reinterpret_cast<device const uchar*>(c.wire) + src + (bit >> 3);
    const uint offset = bit & 7;
    const uint x = read32(p), y = read32(p + 4);
    const ulong w = (ulong(y) << 32) | x;
    return uint2(uint(w >> offset), uint(w >> (offset + 4 * d)));
}

// Every full tile spans an integral number of 64-byte rows, so
// the bit position is relative to the start of the entire group.
// Both callers apply the code mask after choosing the byte.
static inline uint2 vertical_codes(thread const Context& c, uint src, uint d, uint pos) {
    // Select both rows before loading. A code that fits in one row
    // reads it twice. The caller masks away the duplicate high bits.
    const uint bit = (pos >> 6) * d;
    const uint base = src + (pos & 63);
    const uint first = base + (bit >> 3) * 64;
    const uint last = base + ((bit + d - 1) >> 3) * 64;
    const uint shift = bit & 7;
    const uint2 lo = load64(c.wire, first, 0);
    const uint2 hi = load64(c.wire, last, 0);
    const uint mask = (255u >> shift) * ONES8;
    return ((lo >> shift) & mask) | ((hi << (8 - shift)) & ~mask);
}

// Fetch count consecutive codes. Each result word holds four codes, spaced
// stride bits apart. Vertical rows, their boundaries and tails are all handled.
template<bool merged = false, bool aligned = false>
static inline uint2 flat_codes(thread const Context& c, thread const Node& node, uint pos,
                               uint count, thread uint& stride) {
    const uint d = merged ? node.kind : (node.kind & 127);
    if (merged || node.kind >= 128) {
        const uint tile = d == 4 ? 128 : (d == 2 || d == 6 ? 256 : 512);
        const uint end = merged ? node.n : (node.n & ~(tile - 1));
        if (pos < end) {
            stride = 8;
            uint2 v = vertical_codes(c, node.src, d, pos);
            const uint first = 64 - (pos & 63);
            if (!aligned && count > first) {
                const uint q = pos + first;
                uint2 t;
                if (q < end) {
                    t = vertical_codes(c, node.src, d, q);
                } else {
                    const uint2 h = packed_codes(c, node.src, d, q);
                    const uint4 s = uint4(0, 1, 2, 3) * d;
                    const uint m = (1u << d) - 1;
                    t = uint2(as_type<uint>(uchar4((uint4(h.x) >> s) & m)),
                              as_type<uint>(uchar4((uint4(h.y) >> s) & m)));
                }
                const ulong keep = (1ul << (8 * first)) - 1ul;
                v = as_type<uint2>((as_type<ulong>(v) & keep) |
                                   (as_type<ulong>(t) << (8 * first)));
            }
            return v;
        }
    }
    stride = d;
    return packed_codes(c, node.src, d, pos);
}

static inline uint2 lookup(device const uchar* symbols, uint4 a, uint4 b) {
    return uint2(
        as_type<uint>(uchar4(symbols[a.x], symbols[a.y], symbols[a.z], symbols[a.w])),
        as_type<uint>(uchar4(symbols[b.x], symbols[b.y], symbols[b.z], symbols[b.w])));
}

// Exclusive rank in a terminal's subsequence for each of the eight outputs.
static inline void terminal_ranks(uint mask, thread uint4& lo, thread uint4& hi) {
    const uint rank = mask * 0x11111110u;
    lo = (uint4(rank) >> uint4(0, 4, 8, 12)) & 3u;
    hi = (uint4(rank) >> uint4(16, 20, 24, 28)) & 7u;
}

static inline void unpack_addresses(uint2 h, uint d, uint stride, uint base, uint4 ra, uint4 rb,
                                    thread uint4& x, thread uint4& y) {
    const uint m = (1u << d) - 1;
    const uint4 ca = (uint4(h.x) >> (ra * stride)) & m;
    const uint4 cb = (select(uint4(h.x), uint4(h.y), rb > 3u) >> ((rb & 3u) * stride)) & m;
    x = ca + base;
    y = cb + base;
}

// Record symbol addresses. All lookups happen together after traversal.
template<bool merged = false>
static inline void gather_flat(thread const Context& c, thread const Node& node, Segment s,
                               thread Gather& g) {
    const uint4 sa = uint4(0, 4, 8, 12), sb = uint4(16, 20, 24, 28);
    uint4 ra, rb;
    terminal_ranks(s.mask, ra, rb);
    uint4 x, y;
    if (node.kind == 10) {
        // Staged bytes are already symbols. Address each one directly.
        const uint start = node.src + s.pos;
        x = ra + start;
        y = rb + start;
    } else {
        uint stride;
        const uint2 h = flat_codes<merged>(c, node, s.pos, popcount(s.mask), stride);
        unpack_addresses(h, merged ? node.kind : (node.kind & 127), stride, node.aux, ra, rb, x, y);
    }
    g.lo = select(g.lo, x, ((uint4(s.mask) >> sa) & 1u) != 0u);
    g.hi = select(g.hi, y, ((uint4(s.mask) >> sb) & 1u) != 0u);
    g.flat |= s.mask;
}

static inline void absorb_leaf(thread Segment& s, thread Gather& g) {
    if (s.ref & LEAF) {
        g.bytes |= byte_flags(s.mask) * (s.ref & 255);
        s.mask = 0;
    }
}

// Raw bitmaps stay in the guarded body. Only sparse and entropy maps
// need expansion. Both buffers have room for the following word, whose
// unused bits are discarded by route's mask at the end of a run.
static inline device const uchar* bitmap_bytes(thread const Context& c, bool raw,
                                             uint src, uint rank) {
    return raw ? reinterpret_cast<device const uchar*>(c.wire) + src
               : reinterpret_cast<device const uchar*>(c.bitmap + rank);
}

// Each SIMD job writes the exclusive rank of each pair of bitmap
// words. Reconstruct the second rank from its preceding word.
static inline uint pair_rank(thread const Context& c, bool raw, uint src, uint rank, uint w) {
    if (!paired_ranks) return c.ranks[rank + w];
    const uint base = c.ranks[rank + w / 2];
    device const uchar* p = bitmap_bytes(c, raw, src, rank) + 4 * (w & ~1u);
    return base + ((w & 1) ? popcount(read32(p)) : 0u);
}

static inline uint run_bits(thread const Context& c, uint src_offset, uint rank,
                            bool raw, uint pos, thread uint& before) {
    uint bits;
    before = 0;
    if (rank == FULL) {
        device const uchar* src = reinterpret_cast<device const uchar*>(c.wire) + src_offset;
        bits = read16(src + pos / 8) >> (pos & 7);
    } else {
        const uint w = pos >> 5, shift = pos & 31;
        device const uchar* src = bitmap_bytes(c, raw, src_offset, rank) + 4 * w;
        const uint a = read32(src), b = read32(src + 4);
        before = pair_rank(c, raw, src_offset, rank, w) + popcount(a & ((1u << shift) - 1));
        bits = funnel(a, b, shift);
    }
    return bits;
}

// Split a run between both children and resolve literal children at once.
static inline void split(thread const Context& c, thread const Node& node, Segment s,
                         thread Segment& l, thread Segment& r, thread Gather& g) {
    const bool raw = node.kind == 16;
    const uint rank = raw && (node.left & node.right & LEAF) ? FULL : node.rank;
    uint before;
    const uint bits = run_bits(c, node.src, rank, raw, s.pos, before);
    const uint right = route(s.mask, bits);
    l = Segment{node.left, s.pos - before, s.mask ^ right};
    r = Segment{node.right, before, right};
    absorb_leaf(l, g);
    absorb_leaf(r, g);
}

// Split internal children only. A flat child stays in s so it
// and a flat grandchild share the same gather.
static inline void expand(thread const Context& c, thread Segment& s, thread Segment& other,
                          thread Gather& g) {
    other = Segment{LEAF, 0, 0};
    if (!s.mask) return;
    const Node node = c.nodes[s.ref];
    if (is_split(node.kind)) {
        const Segment parent = s;
        split(c, node, parent, s, other, g);
    }
}

// Third level: finish a flat grandchild, or defer a deeper subtree.
static inline void settle(thread const Context& c, Segment s, thread Gather& g,
                          threadgroup Segment* stack, thread uint& top) {
    if (!s.mask) return;
    const Node node = c.nodes[s.ref];
    if (is_split(node.kind)) stack[32 * top++] = s;
    else gather_flat(c, node, s, g);
}

static inline void store(device uchar* out, uint at, uint count, uint2 v) {
    if (count == 8 && !(at & 7)) {
        *reinterpret_cast<device uint2*>(out + at) = v;
    } else if (count == 8) {
        device packed_uchar4 *p = reinterpret_cast<device packed_uchar4 *>(out + at);
        p[0] = packed_uchar4(as_type<uchar4>(v.x));
        p[1] = packed_uchar4(as_type<uchar4>(v.y));
    } else {
        for (uint k = 0; k < count; ++k)
            out[at + k] = uchar((k < 4 ? v.x : v.y) >> (8 * (k & 3)));
    }
}

// Both planners validate framing, construct tile ranges and resolve bypasses.
// The preceding serial dispatch checks each child population against that
// framing. Thus every routed position fits its child by induction from the
// root. Literal pairs require no child indexing. Traversal only reads status
// and must exit before touching prepared data if preparation failed.
//
// Both schedulers tag intermediate tiles in the high bit of n. Their destinations
// are disjoint runs after the symbol tables. Only later dispatches
// can read those runs through the same binding.
static inline device uchar* destination(device uchar* symbols, device uchar* out, thread Tile& tile) {
    bool temporary = (tile.n >> 31) != 0;
    tile.n &= 0x7fffffffu;
    return temporary ? symbols : out;
}

static inline void direct_tile(device const uint* wire, device uchar* symbols,
            device const Node* nodes, device const uint* bitmap,
            device const ushort* ranks, device uchar* out, Tile tile, uint i) {
    if (i >= tile.n) return;
    const uint count = min(8u, tile.n - i);
    const uint at = tile.out + i;
    const uint pos = tile.pos + i;

    if (tile.root & LEAF) {
        store(out, at, count, uint2((tile.root & 255) * ONES8));
        return;
    }
    const Node root = nodes[tile.root];
    if (!is_split(root.kind)) {
        uint2 v;
        if (root.kind == 0) {
            v = uint2((root.left & 255) * ONES8);
        } else if (root.kind == 9) {
            v = load64(wire, root.src + pos, 0);
        } else {
            const Context c = {wire, symbols, nodes, bitmap, ranks};
            const uint d = root.kind & 127;
            const uint m = (1u << d) - 1;
            uint stride;
            // An aligned run of eight never straddles a 64-byte vertical row.
            const uint2 h = flat_codes<false, true>(c, root, pos, count, stride);
            const uint4 s = uint4(0, 1, 2, 3) * stride;
            const uint4 a = (uint4(h.x) >> s) & m;
            const uint4 b = (uint4(h.y) >> s) & m;
            if (d <= 3) {
                // Tables of up to eight symbols fit in two registers.
                device const uchar* p = symbols + root.aux;
                const uint t0 = as_type<uint>(
                    uchar4(*reinterpret_cast<device const packed_uchar4*>(p)));
                uint t1 = t0;
                if (d == 3)
                    t1 = as_type<uint>(
                        uchar4(*reinterpret_cast<device const packed_uchar4*>(p + 4)));
                const uint4 x = select(uint4(t0), uint4(t1), a > 3u) >> ((a & 3u) * 8u);
                const uint4 y = select(uint4(t0), uint4(t1), b > 3u) >> ((b & 3u) * 8u);
                v = uint2(as_type<uint>(uchar4(x & 255u)), as_type<uint>(uchar4(y & 255u)));
            } else {
                v = lookup(symbols, a + root.aux, b + root.aux);
            }
        }
        store(out, at, count, v);
        return;
    }

    // Only literal pairs are assigned to this queue for split roots.
    const uint bits = root.kind == 16
        ? reinterpret_cast<device const uchar*>(wire)[root.src + pos / 8]
        : bitmap[root.rank + pos / 32] >> (pos & 31);
    const uint l = (root.left & 255) * ONES8;
    const uint r = (root.right & 255) * ONES8;
    store(out, at, count, l ^ ((l ^ r) & (byte_flags(spread(bits)) * 255u)));
    return;
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void decode_direct(device const uint* wire [[buffer(0)]],
            device uchar* symbols [[buffer(1)]],
            device const Node* nodes [[buffer(2)]],
            device const Tile* tiles [[buffer(4)]],
            device const uint* bitmap [[buffer(6)]],
            device const ushort* ranks [[buffer(7)]],
            device uchar* out [[buffer(8)]],
            device const uint* error [[buffer(9)]],
            uint group [[threadgroup_position_in_grid]],
            uint thread_id [[thread_index_in_threadgroup]]) {
    if (*error) return;
    Tile tile = tiles[group];
    out = destination(symbols, out, tile);
    const uint i = thread_id * 8;
    direct_tile(wire, symbols, nodes, bitmap, ranks, out, tile, i);
}

// Every tile in a merge queue starts at a nonliteral split with a prepared
// bitmap. The host scheduler also counts actual splits once per block.
static inline void finish_flat(thread const Context& c, Segment s, thread Gather& g) {
    if (!s.mask) return;
    const Node node = c.nodes[s.ref];
    gather_flat(c, node, s, g);
}

// A SIMD group starts on a 256-bit boundary. The tail can lose
// trailing lanes, but every active lane has all of its predecessors.
static inline uint stripe_rank(device const ushort* ranks, uint rank, uint pos, uint entry) {
    if (!paired_ranks)
        return ranks[rank + pos / 32] + popcount(entry & ((1u << (pos & 31)) - 1));
    const uint flags = (entry >> (pos & 31)) & 255u;
    return ranks[rank + (pos / 256) * 4] + simd_prefix_exclusive_sum(popcount(flags));
}

// Specialize away the deferred stack and the deeper node visits for
// shallow trees. A four here denotes an arbitrary number of splits.
template<uint levels>
static inline void merge_tile(thread const Context& c, Tile tile, uint i,
                              device uchar* out, device const uint* error,
                              threadgroup Segment* stack) {
    if (i >= tile.n || *error) return;
    const uint count = min(8u, tile.n - i);
    const uint at = tile.out + i, pos = tile.pos + i;
    const Node root = c.nodes[tile.root];
    // Eight consecutive positions never straddle a root bitmap word.
    const uint entry = read32(bitmap_bytes(c, root.kind == 16, root.src, root.rank) + 4 * (pos / 32));
    const uint before = stripe_rank(c.ranks, root.rank, pos, entry);
    const uint flags = spread(entry >> (pos & 31));
    const uint live = ONES4 >> (4 * (8 - count));
    const uint right = flags & live;
    Gather g = {uint2(0), uint4(0), uint4(0), 0};
    Segment l0 = {root.left, pos - before, live ^ right};
    Segment r0 = {root.right, before, right};
    Segment l1, r1;
    absorb_leaf(l0, g);
    absorb_leaf(r0, g);

    // Start both independent splits before consuming their flat runs.
    expand(c, l0, l1, g);
    expand(c, r0, r1, g);
    if (levels == 3) {
        const Segment runs[4] = {l0, r0, l1, r1};
        for (uint j = 0; j < 4; ++j) {
            Segment s = runs[j], other;
            if (!s.mask) continue;
            expand(c, s, other, g);
            finish_flat(c, s, g);
            finish_flat(c, other, g);
        }
    } else {
        // Pending segments have disjoint nonempty masks, so eight always suffice.
        uint top = 0;
        settle(c, l0, g, stack, top);
        settle(c, l1, g, stack, top);
        settle(c, r0, g, stack, top);
        settle(c, r1, g, stack, top);

        // Deeper trees visit each distinct node once per run of eight bytes.
        // Descend to a flat group first so lanes reach the gather together.
        while (top) {
            Segment s = stack[32 * --top];
            Node node;
            bool terminal = false;
            for (;;) {
                node = c.nodes[s.ref];
                if (!is_split(node.kind)) {
                    terminal = true;
                    break;
                }
                Segment l, r;
                split(c, node, s, l, r, g);
                if (l.mask) {
                    if (r.mask) stack[32 * top++] = r;
                    s = l;
                } else if (r.mask) {
                    s = r;
                } else {
                    break;
                }
            }
            if (terminal) gather_flat(c, node, s, g);
        }
    }
    uint2 v = g.bytes;
    if (g.flat) v |= lookup(c.symbols, g.lo, g.hi) & (byte_flags(g.flat) * 255u);
    store(out, at, count, v);
}

static inline void branch(thread const Context& c, Branch p, bool raw, uint pos, uint mask,
                          thread Segment& l, thread Segment& r) {
    // Even masked lanes participate in the gather. A skipped branch
    // must start at zero, since its input position can exceed a child's n.
    if (!mask || p.src == FULL) {
        l = Segment{0, mask ? pos : 0, mask};
        r = Segment{0, 0, 0};
        return;
    }
    uint before;
    const uint bits = run_bits(c, p.src, p.rank, raw, pos, before);
    const uint right = route(mask, bits);
    l = Segment{0, pos - before, mask ^ right};
    r = Segment{0, before, right};
}

static inline void emit(thread const Context& c, uint4 n, Segment s, thread Gather& g) {
    // Terminal kind is uniform. A literal has one symbol address for
    // the whole run. A staged or packed group computes one per position.
    if (n.x == 0) {
        const uint4 flags = uint4(1, 16, 256, 4096);
        g.lo = select(g.lo, uint4(n.w), (uint4(s.mask) & flags) != 0u);
        g.hi = select(g.hi, uint4(n.w), (uint4(s.mask >> 16) & flags) != 0u);
    } else {
        gather_flat<true>(c, Node{n.x, n.y, n.z, n.w, 0, 0, 0, 0}, s, g);
    }
}

// Two packed terminals can share each output's shift and mask. Select
// the source word before extraction, then perform one symbol lookup.
static inline uint4 binary_addresses(uint2 l, uint2 r, uint4 left, uint4 right,
                                     uint dl, uint dr, uint4 rank, bool4 take_right) {
    const uint4 low = select(uint4(l.x), uint4(r.x), take_right);
    const uint4 high = select(uint4(l.y), uint4(r.y), take_right);
    const uint4 codes = select(low, high, rank > 3u);
    const uint4 shift = (rank & 3u) * select(uint4(dl), uint4(dr), take_right);
    const uint4 mask = select(uint4((1u << left.x) - 1), uint4((1u << right.x) - 1), take_right);
    const uint4 base = select(uint4(left.w), uint4(right.w), take_right);
    return base + ((codes >> shift) & mask);
}

template<bool packed>
static inline void merge_two(device const uint* wire, device uchar* symbols,
                             device const Merge* merges, device const Tile* tiles,
                             device const uint* bitmap, device const ushort* ranks,
                             device uchar* out, device const uint* error,
                             uint group, uint width, uint thread_id) {
    Tile tile = tiles[group];
    out = destination(symbols, out, tile);
    const Context c = {wire, symbols, nullptr, bitmap, ranks};
    const device Merge& m = merges[tile.root];

    if (*error) return;
    // Two packed children need no second bitmap or routing step. Only
    // use unmasked addresses for complete groups of eight outputs.
    if (packed && m.left.src == FULL && m.right.src == FULL && !(tile.n & 7) &&
        m.ll.x >= 1 && m.ll.x <= 8 && m.rl.x >= 1 && m.rl.x <= 8) {
        const uint4 l = m.ll, r = m.rl;
        const Node left = {l.x, l.y, l.z, l.w, 0, 0, 0, 0};
        const Node right = {r.x, r.y, r.z, r.w, 0, 0, 0, 0};
        for (uint i = thread_id * 8; i < tile.n; i += width * 8) {
            const uint pos = tile.pos + i;
            const uint entry = read32(bitmap_bytes(c, m.kind == 16, m.src, m.rank) + 4 * (pos / 32));
            const uint before = stripe_rank(ranks, m.rank, pos, entry);
            const uint flags = entry >> (pos & 31);
            const uint count = popcount(flags & 255);
            uint dl, dr;
            const uint2 cl = flat_codes<true>(c, left, pos - before, 8 - count, dl);
            const uint2 cr = flat_codes<true>(c, right, before, count, dr);
            const bool4 lo = (flags & uint4(1, 2, 4, 8)) != 0u;
            const bool4 hi = (flags & uint4(16, 32, 64, 128)) != 0u;
            const uint mask = spread(flags);
            uint4 la, lb, ra, rb;
            terminal_ranks(mask, ra, rb);
            terminal_ranks(ONES4 ^ mask, la, lb);
            const uint4 a = select(la, ra, lo), b = select(lb, rb, hi);
            const uint4 x = binary_addresses(cl, cr, l, r, dl, dr, a, lo);
            const uint4 y = binary_addresses(cl, cr, l, r, dl, dr, b, hi);
            store(out, tile.out + i, 8, lookup(symbols, x, y));
        }
        return;
    }
    // Each SIMD group covers 256 contiguous bytes. Large queues reuse
    // the same group for all four stripes, short ones run four in parallel.
    for (uint i = thread_id * 8; i < tile.n; i += width * 8) {
        const uint count = min(8u, tile.n - i), pos = tile.pos + i;
        const uint entry = read32(bitmap_bytes(c, m.kind == 16, m.src, m.rank) + 4 * (pos / 32));
        const uint before = stripe_rank(ranks, m.rank, pos, entry);
        const uint live = ONES4 >> (4 * (8 - count));
        const uint right = spread(entry >> (pos & 31)) & live;
        Segment l0, l1, r0, r1;
        branch(c, m.left, m.raw_children & 1, pos - before, live ^ right, l0, l1);
        branch(c, m.right, m.raw_children & 2, before, right, r0, r1);
        Gather g = {};
        emit(c, m.ll, l0, g);
        emit(c, m.rl, r0, g);
        emit(c, m.lr, l1, g);
        emit(c, m.rr, r1, g);
        const uint2 v = lookup(symbols, g.lo, g.hi);
        store(out, tile.out + i, count, v);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void decode_two(device const uint* wire [[buffer(0)]],
            device uchar* symbols [[buffer(1)]],
            device const Merge* merges [[buffer(10)]],
            device const Tile* tiles [[buffer(4)]],
            device const uint* bitmap [[buffer(6)]],
            device const ushort* ranks [[buffer(7)]],
            device uchar* out [[buffer(8)]],
            device const uint* error [[buffer(9)]],
            uint group [[threadgroup_position_in_grid]],
            uint width [[threads_per_threadgroup]],
            uint simd [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
    const uint thread_id = simd * 32 + lane;
    merge_two<false>(wire, symbols, merges, tiles, bitmap, ranks, out, error, group, width, thread_id);
}

[[kernel, max_total_threads_per_threadgroup(32)]]
void decode_packed(device const uint* wire [[buffer(0)]],
            device uchar* symbols [[buffer(1)]],
            device const Merge* merges [[buffer(10)]],
            device const Tile* tiles [[buffer(4)]],
            device const uint* bitmap [[buffer(6)]],
            device const ushort* ranks [[buffer(7)]],
            device uchar* out [[buffer(8)]],
            device const uint* error [[buffer(9)]],
            uint group [[threadgroup_position_in_grid]],
            uint width [[threads_per_threadgroup]],
            uint thread_id [[thread_index_in_simdgroup]]) {
    merge_two<true>(wire, symbols, merges, tiles, bitmap, ranks, out, error, group, width, thread_id);
}

// Each branch sees a contiguous run of at most 32 bits per root word.
// A missing branch has zero routing bits, so it always selects the left end.
struct Window { uint bits, left, right; };

static inline Window window(thread const Context& c, Branch p, bool raw, uint pos, uint active) {
    // An empty run can start past the last bitmap word.
    if (!active) return Window{0, 0, 0};
    if (p.src == FULL) return Window{0, pos, 0};
    if (p.rank == FULL) {
        // Raw literal pairs have no rank. The wire guard covers the
        // end of an unaligned 32-bit window, including its fifth byte.
        device const uchar* src = reinterpret_cast<device const uchar*>(c.wire) + p.src + pos / 8;
        return Window{funnel(read32(src), uint(src[4]), pos & 7), 0, 0};
    }
    uint before;
    const uint bits = run_bits(c, p.src, p.rank, raw, pos, before);
    return Window{bits, pos - before, before};
}

// Each step consumes at most eight bits. Exhausted terminals can stay
// at their end position because subsequent gathers mask them out.
static inline void advance(thread Window& w, uint count, uint right) {
    const uint ones = popcount(right);
    w.bits >>= count;
    w.left += count - ones;
    w.right += ones;
}

// Only the selected left positions are live. Overwrite all other
// addresses from the right arm before issuing any symbol loads.
static inline void seed_left(thread const Context& c, uint4 n, uint pos, uint mask, thread Gather& g) {
    if (n.x == 0) {
        g.lo = g.hi = uint4(n.w);
        return;
    }

    // Eight four-bit codes are one word after dropping a possible
    // leading nibble. The rank field itself gives the shift in bits:
    // move the three rank bits in each nibble to bits 2..4.
    if (n.x == 4) {
        device const uchar* src = reinterpret_cast<device const uchar*>(c.wire) + n.z + pos / 2;
        const uint x = read32(src);
        const uint codes = (pos & 1) ? ((x >> 4) | (uint(src[4]) << 28)) : x;
        const uint r = mask * 0x11111110u;
        const uint4 sa = (uint4(r) >> uint4(0, 2, 6, 10)) & uint4(0, 4, 12, 12);
        const uint4 sb = (uint4(r) >> uint4(14, 18, 22, 26)) & 28u;
        g.lo = n.w + ((uint4(codes) >> sa) & 15u);
        g.hi = n.w + ((uint4(codes) >> sb) & 15u);
        return;
    }
    uint4 lo, hi;
    terminal_ranks(mask, lo, hi);
    if (n.x == 10) {
        g.lo = n.z + pos + lo;
        g.hi = n.z + pos + hi;
        return;
    }
    const uint2 codes = packed_codes(c, n.z, n.x, pos);
    unpack_addresses(codes, n.x, n.x, n.w, lo, hi, g.lo, g.hi);
}

// Seed from the right branch when both terminals supply decoded bytes.
// The left branch will overwrite every remaining live address.
static inline void seed_staged_pair(uint a, uint b, uint first, uint second, thread Gather& g) {
    const uint first_ranks = first * 0x11111110u;
    const uint second_ranks = second * 0x11111110u;
    // Each exclusive rank fits in three bits. Select all eight ranks
    // in parallel before expanding them into byte addresses.
    const uint ranks = first_ranks ^ ((first_ranks ^ second_ranks) & (second * 7u));
    const uint4 flags = uint4(1, 16, 256, 4096);
    const uint4 la = select(uint4(a), uint4(b), (uint4(second) & flags) != 0u);
    const uint4 ha = select(uint4(a), uint4(b), (uint4(second >> 16) & flags) != 0u);
    g.lo = la + ((uint4(ranks) >> uint4(0, 4, 8, 12)) & 3u);
    g.hi = ha + ((uint4(ranks) >> uint4(16, 20, 24, 28)) & 7u);
}

// Eight one- or two-bit codes at an arbitrary bit offset fit in one
// guarded load. Each terminal contributes a contiguous run of codes.
static inline uint narrow_codes(thread const Context& c, uint4 n, uint pos) {
    const uint bit = n.x * pos;
    device const uchar* src = reinterpret_cast<device const uchar*>(c.wire) + n.z;
    return read32(src + (bit >> 3)) >> (bit & 7);
}

// Each nibble holds an exclusive rank times the code width (at most
// 7 * 2 = 14). Select shifts before unpacking, then extract just one
// code per output. The other branch has already supplied its addresses.
static inline void emit_narrow_pair(thread const Context& c, uint4 a, uint4 b, Window w,
                                    uint first, uint second, thread Gather& g) {
    const uint x = narrow_codes(c, a, w.left);
    const uint y = narrow_codes(c, b, w.right);
    const uint left = first * 0x11111110u * a.x;
    const uint right = second * 0x11111110u * b.x;
    const uint shifts = left ^ ((left ^ right) & (second * 15u));
    const uint4 flags = uint4(1, 16, 256, 4096);
    const uint4 am = uint4((1u << a.x) - 1), bm = uint4((1u << b.x) - 1);
    const bool4 p = (uint4(second) & flags) != 0u;
    const bool4 q = (uint4(second >> 16) & flags) != 0u;
    const uint4 sl = (uint4(shifts) >> uint4(0, 4, 8, 12)) & 15u;
    const uint4 sh = (uint4(shifts) >> uint4(16, 20, 24, 28)) & 15u;
    const uint4 lo = select(uint4(a.w), uint4(b.w), p) +
                     ((select(uint4(x), uint4(y), p) >> sl) & select(am, bm, p));
    const uint4 hi = select(uint4(a.w), uint4(b.w), q) +
                     ((select(uint4(x), uint4(y), q) >> sh) & select(am, bm, q));
    g.lo = select(g.lo, lo, (uint4(first | second) & flags) != 0u);
    g.hi = select(g.hi, hi, (uint4((first | second) >> 16) & flags) != 0u);
}

// Large queues assign one aligned root word to each lane. Both child
// windows and the terminal descriptors serve up to four eight-byte runs.
[[kernel, max_total_threads_per_threadgroup(32)]]
void decode_windows(device const uint* wire [[buffer(0)]],
            device uchar* symbols [[buffer(1)]],
            device const Merge* merges [[buffer(10)]],
            device const Tile* tiles [[buffer(4)]],
            device const uint* bitmap [[buffer(6)]],
            device const ushort* ranks [[buffer(7)]],
            device uchar* out [[buffer(8)]],
            device const uint* error [[buffer(9)]],
            uint group [[threadgroup_position_in_grid]],
            uint thread_id [[thread_index_in_simdgroup]]) {
    if (*error) return;
    Tile tile = tiles[group];
    out = destination(symbols, out, tile);
    const uint first = thread_id * 32;
    if (first >= tile.n) return;
    uint remaining = min(32u, tile.n - first);
    const uint pos = tile.pos + first;
    const Context c = {wire, symbols, nullptr, bitmap, ranks};
    const device Merge& m = merges[tile.root];
    const uint word = read32(bitmap_bytes(c, m.kind == 16, m.src, m.rank) + 4 * (pos / 32));
    // One lane owns each word. Odd lanes take their predecessor's word
    // directly from the even lane instead of reloading it. A partial tile
    // only loses trailing lanes, so every source is active.
    uint before;
    if (paired_ranks) {
        const uint even = simd_shuffle(word, ushort(thread_id & ~1u));
        before = ranks[m.rank + pos / 64] + ((thread_id & 1u) ? popcount(even) : 0u);
    } else {
        before = ranks[m.rank + pos / 32];
    }
    const uint valid = FULL >> (32 - remaining);
    uint bits = word & valid;
    Window right = window(c, m.right, m.raw_children & 2, before, bits);
    const uint4 ll = m.ll, lr = m.lr, rl = m.rl, rr = m.rr;
    uint at = tile.out + first;

    // A complete word with an unsplit, nonvertical left terminal needs
    // only one routing step. Tail words keep the masked path below so
    // unused output lanes never read speculative symbol addresses.
    if (remaining == 32 && m.left.src == FULL && ll.y == 0) {
        uint cursor = (valid ^ bits) ? pos - before : 0u;
        for (;;) {
            const uint r = spread(bits);
            const uint l = ONES4 ^ r;
            const uint rr_mask = route(r, right.bits);
            Gather g = {};
            seed_left(c, ll, cursor, l, g);
            emit(c, rl, Segment{0, right.left, r ^ rr_mask}, g);
            emit(c, rr, Segment{0, right.right, rr_mask}, g);
            store(out, at, 8, lookup(symbols, g.lo, g.hi));
            if (remaining == 8) return;
            const uint n = popcount(r);
            cursor += 8 - n;
            advance(right, n, rr_mask);
            bits >>= 8;
            remaining -= 8;
            at += 8;
        }
    }

    Window left = window(c, m.left, m.raw_children & 1, pos - before, valid ^ bits);
    for (;;) {
        const uint count = min(8u, remaining);
        const uint r = spread(bits);
        const uint l = (ONES4 >> (4 * (8 - count))) ^ r;
        const uint lr_mask = route(l, left.bits);
        const uint rr_mask = route(r, right.bits);
        Gather g = {};
        if (rl.x == 10 && rr.x == 10 && count == 8) {
            seed_staged_pair(rl.z + right.left, rr.z + right.right, r ^ rr_mask, rr_mask, g);
        } else {
            emit(c, rl, Segment{0, right.left, r ^ rr_mask}, g);
            emit(c, rr, Segment{0, right.right, rr_mask}, g);
        }
        if (ll.x >= 1 && ll.x <= 2 && lr.x >= 1 && lr.x <= 2 && !(ll.y | lr.y)) {
            emit_narrow_pair(c, ll, lr, left, l ^ lr_mask, lr_mask, g);
        } else {
            emit(c, ll, Segment{0, left.left, l ^ lr_mask}, g);
            emit(c, lr, Segment{0, left.right, lr_mask}, g);
        }
        store(out, at, count, lookup(symbols, g.lo, g.hi));
        if (remaining <= 8) break;
        const uint n = popcount(r);
        advance(left, 8 - n, lr_mask);
        advance(right, n, rr_mask);
        bits >>= 8;
        remaining -= 8;
        at += 8;
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void decode_three(device const uint* wire [[buffer(0)]],
            device uchar* symbols [[buffer(1)]],
            device const Node* nodes [[buffer(2)]],
            device const Tile* tiles [[buffer(4)]],
            device const uint* bitmap [[buffer(6)]],
            device const ushort* ranks [[buffer(7)]],
            device uchar* out [[buffer(8)]],
            device const uint* error [[buffer(9)]],
            uint group [[threadgroup_position_in_grid]],
            uint simd [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]]) {
    const uint thread_id = simd * 32 + lane;
    const Context c = {wire, symbols, nodes, bitmap, ranks};
    Tile tile = tiles[group];
    out = destination(symbols, out, tile);
    merge_tile<3>(c, tile, thread_id * 8, out, error, nullptr);
}

[[kernel, max_total_threads_per_threadgroup(32)]]
void decode_simd(device const uint* wire [[buffer(0)]],
            device uchar* symbols [[buffer(1)]],
            device const Node* nodes [[buffer(2)]],
            device const Tile* tiles [[buffer(4)]],
            device const uint* bitmap [[buffer(6)]],
            device const ushort* ranks [[buffer(7)]],
            device uchar* out [[buffer(8)]],
            device const uint* error [[buffer(9)]],
            uint group [[threadgroup_position_in_grid]],
            uint thread_id [[thread_index_in_simdgroup]]) {
    const Context c = {wire, symbols, nodes, bitmap, ranks};
    // Each lane has eight private slots, striped across one SIMD group.
    // A quarter tile per group keeps the allocation at 3 KiB.
    threadgroup Segment pending[32 * 8];
    const uint i = ((group & 3) * 32 + thread_id) * 8;
    Tile tile = tiles[group / 4];
    out = destination(symbols, out, tile);
    merge_tile<4>(c, tile, i, out, error, pending + thread_id);
}

// GPU counterpart of schedule.rs. A thread owns one validated tree.
// Direct and general runs read only original data. The last three queues
// merge two levels each, deepest first. Counters double as indirect grids.
struct Queues {
    device const Node* nodes;
    device Tile* tiles;
    device Merge* merges;
    device atomic_uint* grids;
    device uchar* symbols;
    uint stride, identity, cursor, budget;
};

static inline void enqueue(thread Queues& q, uint queue, uint root, uint out, uint n, bool temp) {
    uint count = (n + 1023) / 1024;
    uint groups = queue == 1 ? 4 : 1;
    uint start = atomic_fetch_add_explicit(q.grids + queue * 4, groups * count,
                                           memory_order_relaxed) / groups;
    for (uint i = 0; i < count; ++i) {
        uint pos = i * 1024;
        q.tiles[queue * q.stride + start + i] =
            Tile{root, pos, out + pos, min(n - pos, 1024u) | (temp ? LEAF : 0)};
    }
}

static inline bool split_at(device const Node* nodes, uint id) {
    return !(id & LEAF) && is_split(nodes[id].kind);
}

static inline bool at_most_two(device const Node* nodes, uint id) {
    if (!split_at(nodes, id)) return true;
    const Node n = nodes[id];
    for (uint i = 0; i < 2; ++i) {
        uint child = i ? n.right : n.left;
        if (split_at(nodes, child) &&
            (split_at(nodes, nodes[child].left) || split_at(nodes, nodes[child].right))) return false;
    }
    return true;
}

// Reserve only the grandchildren that need decoded scratch. A wide
// subtree can often merge directly from packed terminals. Reserve all
// siblings before descending so a deeper pass cannot take their space.
template<uint pass>
static inline bool schedule_merge(thread Queues& q, uint id, uint out) {
    const Node root = q.nodes[id];
    uint bytes = 0;
    Merge m = {};
    m.src = root.src;
    m.rank = root.rank;
    m.kind = root.kind;
    for (uint side = 0; side < 2; ++side) {
        const uint child = side ? root.right : root.left;
        const bool split = split_at(q.nodes, child);
        Branch branch = {FULL, 0};
        uint a = child, b = LEAF;
        if (split) {
            const Node n = q.nodes[child];
            a = n.left;
            b = n.right;
            const bool pair = n.kind == 16 && (a & b & LEAF);
            branch = Branch{n.src, pair ? FULL : n.rank};
            if (n.kind == 16) m.raw_children |= 1 << side;
        }
        if (side) m.right = branch;
        else m.left = branch;
        for (uint j = 0; j < 2; ++j) {
            const uint ref = j ? b : a;
            uint4 t;
            if (ref & LEAF) {
                t = uint4(0, 0, 0, q.identity + (ref & 255));
            } else {
                const Node n = q.nodes[ref];
                if (!is_split(n.kind)) {
                    const uint d = n.kind & 127;
                    const uint tile = d == 4 ? 128 : (d == 2 || d == 6 ? 256 : 512);
                    t = uint4(d, n.kind >= 128 ? n.n & ~(tile - 1) : 0, n.src, n.aux);
                } else if (n.kind == 16 && (n.left & n.right & LEAF)) {
                    const uint aux = q.identity + 256 + 2 * ref;
                    q.symbols[aux] = uchar(n.left);
                    q.symbols[aux + 1] = uchar(n.right);
                    t = uint4(1, 0, n.src, aux);
                } else {
                    // Keep the node reference until this merge fits.
                    t = uint4(10, 0, ref, 0);
                    bytes += n.n;
                }
            }
            if (!side && !j) m.ll = t;
            if (!side && j) m.lr = t;
            if (side && !j) m.rl = t;
            if (side && j) m.rr = t;
        }
    }
    if (bytes > q.budget) return false;
    q.budget -= bytes;
    for (uint j = 0; j < 4; ++j) {
        thread uint4& t = j == 0 ? m.ll : j == 1 ? m.lr : j == 2 ? m.rl : m.rr;
        if (t.x != 10) continue;
        const uint ref = t.z;
        const Node n = q.nodes[ref];
        const uint start = (q.cursor + 7) & ~7u;
        q.cursor = start + n.n;
        t.z = start;
        if (n.left & n.right & LEAF) {
            enqueue(q, 0, ref, start, n.n, true);
            continue;
        }
        if constexpr (pass > 3) {
            if (schedule_merge<pass - 1>(q, ref, start)) continue;
        }
        const bool shallow = at_most_two(q.nodes, n.left) && at_most_two(q.nodes, n.right);
        enqueue(q, shallow ? 2 : 1, ref, start, n.n, true);
    }
    q.merges[id] = m;
    enqueue(q, pass, id, out, root.n, pass != 5);
    return true;
}

kernel void schedule_blocks(device uchar* symbols [[buffer(1)]],
            device const Node* nodes [[buffer(2)]],
            device Tile* runs [[buffer(4)]],
            device atomic_uint* status [[buffer(9)]],
            device Merge* merges [[buffer(10)]],
            constant Counts& c [[buffer(11)]],
            constant uint& blocks [[buffer(15)]],
            uint i [[thread_position_in_grid]]) {
    if (i < 256) symbols[c.symbols + i] = uchar(i);
    if (i >= blocks || atomic_load_explicit(status, memory_order_relaxed)) return;
    const Tile run = runs[i];
    // The identity table and raw-pair alphabets precede the scratch.
    // Disjoint intervals include alignment at all three depths.
    // Root grandchildren sum to at most run.n, so the root always fits.
    const uint start = c.symbols + 256 + 2 * c.nodes + run.out
                     + 8 * (4 + 16 + 64) * i;
    const uint stride = atomic_load_explicit(status + 1, memory_order_relaxed);
    Queues q = {nodes, runs + blocks, merges, status + 4, symbols,
                stride, c.symbols, start, run.n};
    if (!split_at(nodes, run.root) || (nodes[run.root].left & nodes[run.root].right & LEAF)) {
        enqueue(q, 0, run.root, run.out, run.n, false);
    } else {
        schedule_merge<5>(q, run.root, run.out);
    }
}

// Small batches and plans exceeding the indirect buffer limits use a
// single traversal dispatch. Select direct or general decode per tile.
[[kernel, max_total_threads_per_threadgroup(32)]]
void decode_planned(device const uint* wire [[buffer(0)]],
            device uchar* symbols [[buffer(1)]],
            device const Node* nodes [[buffer(2)]],
            device const Tile* tiles [[buffer(4)]],
            device const uint* bitmap [[buffer(6)]],
            device const ushort* ranks [[buffer(7)]],
            device uchar* out [[buffer(8)]],
            device const uint* error [[buffer(9)]],
            constant uint& blocks [[buffer(15)]],
            uint group [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_simdgroup]]) {
    if (*error) return;
    const Tile tile = planned_tile(tiles, blocks, group / 4);
    const uint i = ((group & 3) * 32 + lane) * 8;
    bool direct = (tile.root & LEAF) != 0;
    if (!direct) {
        const Node root = nodes[tile.root];
        direct = !is_split(root.kind) || (root.left & root.right & LEAF);
    }
    threadgroup Segment pending[32 * 8];
    if (direct) {
        direct_tile(wire, symbols, nodes, bitmap, ranks, out, tile, i);
    } else {
        const Context c = {wire, symbols, nodes, bitmap, ranks};
        merge_tile<4>(c, tile, i, out, error, pending + lane);
    }
}

// Runtime compilation appends the same parser from Rust's include_str!.
#ifndef PIVCO_EMBEDDED
#include "../../gpu-support/plan.h"
#endif
