// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

// Compiled as both CUDA and Metal. Each block is independent. Only the
// directory and tree templates are trusted. Keep the marker grammar in
// sync with src/codec/node_wire.rs and src/bitmap_rans.rs.
#ifdef __METAL_VERSION__
#define PLAN_REF thread
#define PLAN_PTR device
#define PLAN_FN inline
#else
#define PLAN_REF
#define PLAN_PTR
#define PLAN_FN __device__ inline
#endif

// Match the host PlanRun and Template. Per-block bounds exist only in registers.
struct PlanRun {
    uint first, directory, body, header, base, rank, tile, out, remaining;
    uint shape, alphabet;
    unsigned short count;
    unsigned char splits, depth;
};
static_assert(sizeof(PlanRun) == 48, "PlanRun ABI");

struct PlanBlock {
    uint header, header_end, body, body_end, shape, alphabet, count;
    uint base, rank, rank_end, tile, out, len;
};

PLAN_FN PlanBlock expand_block(PLAN_PTR const unsigned char* wire, PLAN_PTR const PlanRun* runs,
                               uint run_count, uint count, uint i) {
    uint lo = 0, hi = run_count;
    if (run_count == count) lo = i;
    else while (lo + 1 < hi) {
        const uint mid = lo + (hi - lo) / 2;
        if (runs[mid].first <= i) lo = mid;
        else hi = mid;
    }
    const PlanRun r = runs[lo];
    const uint j = i - r.first;
    // Only the final block of a container can be short. All earlier blocks
    // in this run reserve the same number of nodes, rank words and tiles.
    const uint remaining = r.remaining - j * 32768;
    const uint n = remaining < 32768 ? remaining : 32768;
    const uint rank = r.rank + j * (1024u * r.depth + r.splits);
    PLAN_PTR const unsigned char* d = wire + r.directory + 8 * j;
    return PlanBlock{r.header + u32le(d), r.header + u32le(d + 8),
                     r.body + (u32le(d + 4) & ~LEAF), r.body + (u32le(d + 12) & ~LEAF),
                     r.shape, r.alphabet, r.count, r.base + j * r.count, rank,
                     rank + ((n + 31) / 32) * r.depth + r.splits,
                     r.tile + j * 32, r.out + j * 32768, n};
}

// The host stores only topology. Rebuild the mutable descriptor in registers.
PLAN_FN Node expand_shape(uint code, uint alphabet) {
    const uint kind = code & 255;
    const uint x = (code >> 14) & 511, y = code >> 23;
    const uint left = (x & 256) ? LEAF | (x & 255) : x;
    const uint right = (y & 256) ? LEAF | (y & 255) : y;
    const uint aux = kind == 16 ? 0 : alphabet + x;
    return Node{kind, (code >> 8) & 63, 0, aux, left, right, FULL, FULL};
}

#ifndef __METAL_VERSION__
__device__ inline void compact_block(PlanBlock b, const Node* nodes, uint4* compact, uint lane) {
    __syncwarp();
    for (uint j = lane; j < b.count; j += 32) {
        const uint index = b.base + j;
        if (nodes[index].n) compact[index] = native_node(nodes[index]);
    }
}
#endif

// The planner writes one run per block. A full block has 32 tiles.
// A short final block in an earlier view can shift later tile indices.
// In that case find the last run starting at or before this tile.
PLAN_FN Tile planned_tile(PLAN_PTR const Tile* runs, uint count, uint tile) {
    uint lo = tile / 32;
    Tile run = runs[lo];
    if (tile - run.pos >= (run.n + 1023) / 1024) {
        uint hi = count;
        while (lo + 1 < hi) {
            const uint mid = lo + (hi - lo) / 2;
            if (runs[mid].pos <= tile) lo = mid;
            else hi = mid;
        }
        run = runs[lo];
    }
    const uint pos = (tile - run.pos) * 1024;
    const uint rem = run.n - pos;
    return Tile{run.root, pos, run.out + pos, rem < 1024 ? rem : 1024};
}

// A reverse pass resolves chains before their parents. Zero-population
// children have no descriptor and can never be reached after validation.
PLAN_FN uint plan_child(PLAN_PTR const Node* nodes, uint child) {
    // Specialized merges may visit both children even when one supplies
    // no bytes. Give an empty edge a safe literal after recording the
    // expected population. Preparation still checks the original split.
    if (!(child & LEAF) && !nodes[child].n) return LEAF;
    if (!(child & LEAF) && nodes[child].kind == 64)
        return nodes[child].left;
    return child;
}

// Sparse pairs and entropy streams carry a trailing u16 field. Both
// planners bound the full header before reading this field.
PLAN_FN bool has_extra(uint marker, bool pair) {
    return marker >= 128 || (pair && (marker == 3 || marker == 4));
}

// Convert a nonconstant split to a bitmap job. Invalid markers, sparse
// counts and coded lengths must fail before publishing a payload offset.
PLAN_FN bool plan_bitmap(PLAN_REF Node& node, uint marker, uint right, bool pair,
                         PLAN_PTR const unsigned char* extra, PLAN_REF uint& bytes,
                         PLAN_REF uint& alignment) {
    if (right > node.n) return false;
    if (!pair) node.expected_right = right;
    if (marker == 0) {
        bytes = (node.n + 7) / 8;
    } else if (marker == 3 || marker == 4) {
        node.aux = pair ? u16le(extra) : marker == 3 ? right : node.n - right;
        if (!node.aux || node.aux > node.n / 64) return false;
        node.kind = marker + 14;
        bytes = node.aux * 2;
        alignment = 2;
    } else if ((marker & 0xb0) == 0x80) {
        bytes = u16le(extra);
        if (bytes < 128 || bytes % 2) return false;
        node.kind = 32 + (marker & 15) + ((marker & 64) >> 2);
        node.aux = bytes;
        alignment = 4;
    } else return false;
    return true;
}

PLAN_FN bool parse_block(PlanBlock b, PLAN_PTR const unsigned char* wire, PLAN_PTR const uint* shapes,
                        PLAN_PTR Node* nodes, PLAN_PTR Tile* tiles) {
    // A valid bitmap has at least one rank word, so its offset is never
    // FULL. Use this sentinel in the descriptor instead of a job array.
    // A skipped subtree consumes no header or payload bytes.
    for (uint i = 0; i < b.count; ++i) {
        nodes[b.base + i].rank = FULL;
        nodes[b.base + i].n = 0;
    }
    if ((b.body_end - b.body) % 4) return false;
    uint h = b.header, p = b.body, rank = b.rank;
    // Keep the next preorder population in a register. For a split
    // with two subtrees only the deferred right population needs storage.
    uint next = b.len;
    bool bypass = false;
    for (uint i = 0; i < b.count; ++i) {
        const uint index = b.base + i;
        const uint n = next ? next : nodes[index].n;
        next = 0;
        if (!n) continue;
        Node node = expand_shape(shapes[b.shape + i], b.alphabet);
        node.n = n;
        node.rank = FULL;
        uint bytes = 0;
        bool prepare_job = false;
        if (node.kind == 16) {
            if (h == b.header_end) return false;
            const uint marker = wire[h++];
            const bool pair = (node.left & node.right & LEAF) != 0;
            if (!(node.left & LEAF)) node.left += b.base;
            if (!(node.right & LEAF)) node.right += b.base;
            uint right = 0;
            if (marker == 1 || marker == 2) {
                right = marker == 2 ? n : 0;
                node.kind = 64;
                bypass = true;
            } else {
                if (!pair) {
                    if (b.header_end - h < 2) return false;
                    right = u16le(wire + h);
                    h += 2;
                }
                uint alignment = 1;
                const uint extra = has_extra(marker, pair) ? 2 : 0;
                if (extra > b.header_end - h ||
                    !plan_bitmap(node, marker, right, pair, wire + h, bytes, alignment))
                    return false;
                h += extra;
                while ((p - b.body) % alignment) {
                    if (p == b.body_end || wire[p++] != 0) return false;
                }
                prepare_job = marker != 0 || !pair;
            }
            // The compiled tree and the wire stream are both in preorder.
            bypass |= (!right && !(node.right & LEAF)) || (right == n && !(node.left & LEAF));
            if (!(node.left & LEAF)) next = n - right;
            if (!(node.right & LEAF)) {
                if (node.right == index + 1) next = right;
                else nodes[node.right].n = right;
            }
            if (marker == 2) node.left = node.right;
        } else {
            bytes = node.kind == 9 ? n : (n * (node.kind & 127) + 7) / 8;
        }
        if (bytes > b.body_end - p) return false;
        node.src = p;
        p += bytes;
        if (prepare_job) {
            const uint words = (n + 31) / 32;
            if (words > b.rank_end - rank) return false;
            node.rank = rank;
            rank += words;
        }
        nodes[index] = node;
    }
    if (h != b.header_end || b.body_end - p >= 4) return false;
    while (p < b.body_end) if (wire[p++] != 0) return false;
    uint root = b.base;
    if (bypass) {
        for (uint i = b.count; i > 0; --i) {
            const uint index = b.base + i - 1;
            if (!nodes[index].n) continue;
            Node node = nodes[index];
            if (node.kind < 16 || node.kind > 64) continue;
            node.left = plan_child(nodes, node.left);
            node.right = plan_child(nodes, node.right);
            nodes[index] = node;
        }
        root = plan_child(nodes, b.base);
    }
    tiles[0] = Tile{root, b.tile, b.out, b.len};
    return true;
}

// A late error (for example, nonzero padding) may follow valid jobs.
// Suppress those jobs too, including in the serial and fused kernels.
PLAN_FN bool plan_block(PlanBlock b, PLAN_PTR const unsigned char* wire, PLAN_PTR const uint* shapes,
                        PLAN_PTR Node* nodes, PLAN_PTR Tile* tiles) {
    if (parse_block(b, wire, shapes, nodes, tiles)) return true;
    for (uint i = 0; i < b.count; ++i) nodes[b.base + i].rank = FULL;
    return false;
}

// A 32-lane group owns one block. Each lane retains one node in registers.
// Prefix sums locate headers, payloads and rank ranges without a CPU scan.
#ifdef __METAL_VERSION__
PLAN_FN uint broadcast(uint x, uint lane) { return simd_shuffle(x, ushort(lane & 31)); }
PLAN_FN uint plan_mask(bool p) { return uint(ulong(simd_ballot(p))); }
PLAN_FN uint first_set(uint x) { return ctz(x); }
PLAN_FN uint prefix(uint x, uint) { return simd_prefix_exclusive_sum(x); }
#else
PLAN_FN uint broadcast(uint x, uint lane) { return __shfl_sync(FULL, x, lane & 31); }
PLAN_FN uint plan_mask(bool p) { return __ballot_sync(FULL, p); }
PLAN_FN uint first_set(uint x) { return __ffs(x) - 1; }
PLAN_FN uint prefix(uint x, uint lane) {
    uint sum = x;
    #pragma unroll
    for (uint step = 1; step < 32; step *= 2) {
        const uint prev = __shfl_up_sync(FULL, sum, step);
        if (lane >= step) sum += prev;
    }
    return sum - x;
}
#endif

PLAN_FN bool plan_group(PlanBlock b, PLAN_PTR const unsigned char* wire, PLAN_PTR const uint* shapes,
                        PLAN_PTR Node* nodes, PLAN_PTR Tile* tiles,
                        uint lane) {
    const uint size = b.header_end - b.header;
    if (b.count > 32 || size > 64)
        return lane != 0 || plan_block(b, wire, shapes, nodes, tiles);

    const bool live = lane < b.count;
    Node node = live ? expand_shape(shapes[b.shape + lane], b.alphabet) : Node{};
    const uint index = b.base + lane;
    // Cache overlapping header windows for the marker and optional count.
    const uint start = 2 * lane;
    uint window = 0;
    for (uint j = 0; j < 4; ++j)
        if (start + j < size) window |= uint(wire[b.header + start + j]) << (8 * j);
    // Templates store the parent lane in n until the population is known.
    // Bit 5 marks a right child. Trees wider than a warp take plan_block.
    const uint parent = node.n;
    const bool is_internal = node.kind == 16;
    const bool pair = (node.left & node.right & LEAF) != 0;
    uint marker = 0, right = 0, extra = 0, n = 0;
    // Start with raw header widths, then correct offsets in parallel.
    // In preorder each width depends only on preceding nodes. Once all
    // widths agree, the positions match an ordered parse by induction.
    uint span = !is_internal ? 0 : pair ? 1 : 3;
    for (uint attempt = 0; ; ++attempt) {
        // Offset guesses never index payload memory. Fall back to
        // ordered parsing when corrections cascade across the tree.
        if (attempt >= 4)
            return lane != 0 || plan_block(b, wire, shapes, nodes, tiles);
        const uint pos = prefix(span, lane);
        const uint field = broadcast(window, pos / 2) >> (8 * (pos & 1));
        marker = field & 255;
        const bool bypass = marker == 1 || marker == 2;
        const uint length = bypass || pair ? 1 : 3;
        const uint extra_size = has_extra(marker, pair) ? 2 : 0;
        extra = pos + length;
        right = !span || pair || bypass ? 0 : ((field >> 8) & 65535);
        // Propagate the populations. A right child gets a literal count
        // and a left child subtracts that count from its parent. Bypasses
        // either forward the parent unchanged or set population zero.
        const uint tag = broadcast(marker, parent);
        const uint nr = broadcast(right, parent);
        const bool is_right = parent >= 32;
        const bool inherit = tag == 2 ? is_right : !is_right;
        // Pointer jumping adds signed differences modulo 2^32. The
        // final right <= population check rejects underflow at its source.
        uint link = inherit && lane ? parent & 31 : 32;
        n = !lane ? b.len : inherit ? -nr : nr;
        while (plan_mask(link < 32)) {
            const uint delta = broadcast(n, link);
            const uint next = broadcast(link, link);
            if (link < 32) {
                n += delta;
                link = next;
            }
        }
        if (!live) n = 0;
        const uint actual = is_internal && n ? length + extra_size : 0;
        if (!plan_mask(actual != span)) {
            if (broadcast(pos + span, 31) != size) return false;
            break;
        }
        span = actual;
    }
    if ((b.body_end - b.body) % 4) return false;
    node.n = n;
    const bool split = n && is_internal;
    uint bytes = 0, align = 1;
    bool bad = false, job = false;
    if (split) {
        if (marker == 1 || marker == 2) {
            node.kind = 64;
            if (marker == 2) node.left = node.right;
        } else {
            job = marker != 0 || !pair;
            bad = !plan_bitmap(node, marker, right, pair, wire + b.header + extra, bytes, align);
        }
    } else if (n) {
        bytes = node.kind == 9 ? n : (n * (node.kind & 127) + 7) / 8;
    }
    if (plan_mask(bad)) return false;

    // Scan the unpadded byte counts, then add alignment in stream order.
    const uint words = job ? (n + 31) / 32 : 0;
    const uint rank = prefix(words, lane);
    uint pos = prefix(bytes, lane), pad = 0;
    uint aligned = plan_mask(align > 1 && lane != 0);
    while (aligned) {
        const uint i = first_set(aligned);
        aligned &= aligned - 1;
        const uint delta = broadcast((-pos) & (align - 1), i);
        if (lane == i) pad = delta;
        if (lane >= i) pos += delta;
    }
    const uint end = broadcast(pos + bytes, 31);
    const uint length = b.body_end - b.body;
    if (end > length || length - end >= 4 || broadcast(rank + words, 31) > b.rank_end - b.rank)
        return false;
    for (uint j = 0; j < pad; ++j) bad |= wire[b.body + pos - pad + j] != 0;
    if (lane < length - end) bad |= wire[b.body + end + lane] != 0;
    if (plan_mask(bad)) return false;

    // Collapse constant chains before publishing the root and child links.
    uint ref = live && !n ? LEAF : split && node.kind == 64 ? node.left : lane;
    for (uint mask = plan_mask(ref != lane); mask; ) {
        const uint next = broadcast(ref, ref);
        const uint old = ref;
        if (!(ref & LEAF)) ref = next;
        mask = plan_mask(old != ref);
    }
    const uint left = broadcast(ref, node.left);
    const uint right_ref = broadcast(ref, node.right);
    if (split) {
        if (!(node.left & LEAF)) node.left = left & LEAF ? left : b.base + left;
        if (!(node.right & LEAF)) node.right = right_ref & LEAF ? right_ref : b.base + right_ref;
    }
    if (live && !n) { nodes[index].n = 0; nodes[index].rank = FULL; }
    if (n) {
        node.src = b.body + pos;
        node.rank = job ? b.rank + rank : FULL;
        nodes[index] = node;
    }
    const uint root = broadcast(ref, 0);
    if (!lane) tiles[0] = Tile{root & LEAF ? root : b.base + root, b.tile, b.out, b.len};
    return true;
}

#ifdef __METAL_VERSION__
kernel void plan_prepare(device const uchar* wire [[buffer(0)]],
                        device Node* nodes [[buffer(2)]],
                        device Tile* tiles [[buffer(4)]], device atomic_uint* error [[buffer(9)]],
                        device const uint* tables [[buffer(5)]],
                        device uint* bitmap [[buffer(6)]], device ushort* ranks [[buffer(7)]],
                        constant Counts& c [[buffer(11)]],
                        device const uint* shapes [[buffer(12)]],
                        device const PlanRun* runs [[buffer(3)]],
                        constant uint2& counts [[buffer(15)]],
                        uint i [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint scratch[1024];
    const PlanBlock b = expand_block(wire, runs, counts.y, counts.x, i);
    if (!lane && !plan_block(b, wire, shapes, nodes, tiles + i)) fail(error);
    simdgroup_barrier(mem_flags::mem_device);
    if (nodes[b.base].rank != FULL)
        prepare_node(nodes[b.base], lane, wire, tables, bitmap, ranks, error, c, scratch);
}

kernel void plan_serial(device const uchar* wire [[buffer(0)]],
                        device Node* nodes [[buffer(2)]],
                        device Tile* tiles [[buffer(4)]], device atomic_uint* error [[buffer(9)]],
                        device const uint* shapes [[buffer(12)]],
                        device const PlanRun* runs [[buffer(3)]],
                        constant uint2& counts [[buffer(15)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= counts.x) return;
    const PlanBlock b = expand_block(wire, runs, counts.y, counts.x, tid);
    if (!plan_block(b, wire, shapes, nodes, tiles + tid))
        fail(error);
}

kernel void plan_blocks(device const uchar* wire [[buffer(0)]],
                        device Node* nodes [[buffer(2)]],
                        device Tile* tiles [[buffer(4)]], device atomic_uint* error [[buffer(9)]],
                        device const uint* shapes [[buffer(12)]],
                        device const PlanRun* runs [[buffer(3)]],
                        constant uint2& counts [[buffer(15)]], uint i [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint count = counts.x, run_count = counts.y;
#else
__global__ void plan_blocks(const uint8_t* wire, Node* nodes, Tile* tiles,
                            uint* error, const uint* shapes,
                            const PlanRun* runs, uint run_count, uint count, uint4* compact) {
    const uint i = blockIdx.x * BITMAP_WARPS + threadIdx.x / 32;
    const uint lane = threadIdx.x % 32;
#endif
    if (i >= count) return;
    const PlanBlock b = expand_block(wire, runs, run_count, count, i);
    const bool ok = plan_group(b, wire, shapes, nodes, tiles + i, lane);
#ifndef __METAL_VERSION__
    if (__all_sync(FULL, ok)) compact_block(b, nodes, compact, lane);
#endif
    if (!ok) {
        // Early exits are uniform, except when lane zero runs plan_block.
        // That fallback initializes all jobs itself.
        if (lane < b.count) nodes[b.base + lane].rank = FULL;
        fail(error);
    }
}
#undef PLAN_REF
#undef PLAN_PTR
#undef PLAN_FN
