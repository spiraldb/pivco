/* AV1 msac replay harness for the entropy-swap experiment.
 *
 * Reads a trace written by the instrumented dav1d (DAV1D_MSAC_TRACE=...), and for every tile:
 *   decode replay: copy the tile's initial CdfContext snapshot into a scratch context,
 *     dav1d_msac_init() on the original tile bytes, then call the real dav1d msac entry points
 *     (x86 asm: adapt4/8 sse2, adapt16 avx2, bool_adapt/bool_equi/bool/hi_tok sse2) in the
 *     recorded order with the recorded CDF offsets and n_symbols; every decoded value is
 *     checked against the recorded one.  No reconstruction, no context derivation.
 *   encode replay: a port of libaom's od_ec encoder (aom_dsp/entenc.c) plus the CDF adaptation
 *     (identical to dav1d's / libaom update_cdf) re-encodes the recorded op sequence from the
 *     same snapshot; the output is decoded again with the dav1d replay and checked.
 * Times are best-of-N over the whole file (all tiles), single thread.
 *
 * usage: msac_replay <trace.mstr> [reps] -> one JSON object on stdout
 */
#include "config.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include "src/cpu.h"
#include "src/msac.h"

enum { OP_ADAPT4 = 1, OP_ADAPT8, OP_ADAPT16, OP_BOOL_ADAPT, OP_BOOL_EQUI, OP_BOOL, OP_HI_TOK };

typedef struct __attribute__((packed)) TraceOp {
    uint8_t kind, n, val, file;
    uint16_t line, pad;
    uint32_t off;
} TraceOp;

typedef struct Tile {
    uint32_t seq, frame, disable, cdf_bytes;
    int32_t row, col;
    const uint8_t *data; uint64_t sz;
    const uint16_t *snap;
    const TraceOp *ops; uint64_t nops;
    uint8_t *enc; uint32_t enc_sz;
} Tile;

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

static uint16_t scratch[16384] __attribute__((aligned(64)));

/* returns number of mismatching ops */
static uint64_t decode_tile(const Tile *t, const uint8_t *data, size_t sz) {
    MsacContext s;
    uint16_t *const cdf = scratch;
    memcpy(cdf, t->snap, t->cdf_bytes);
    dav1d_msac_init(&s, data, sz, t->disable);
    uint64_t bad = 0;
    const TraceOp *o = t->ops, *const e = t->ops + t->nops;
    for (; o < e; o++) {
        unsigned v;
        switch (o->kind) {
        case OP_ADAPT4: v = dav1d_msac_decode_symbol_adapt4(&s, cdf + o->off, o->n); break;
        case OP_ADAPT8: v = dav1d_msac_decode_symbol_adapt8(&s, cdf + o->off, o->n); break;
        case OP_ADAPT16: v = dav1d_msac_decode_symbol_adapt16(&s, cdf + o->off, o->n); break;
        case OP_BOOL_ADAPT: v = dav1d_msac_decode_bool_adapt(&s, cdf + o->off); break;
        case OP_BOOL_EQUI: v = dav1d_msac_decode_bool_equi(&s); break;
        case OP_BOOL: v = dav1d_msac_decode_bool(&s, o->off); break;
        case OP_HI_TOK: v = dav1d_msac_decode_hi_tok(&s, cdf + o->off); break;
        default: v = 0xffff;
        }
        bad += v != o->val;
    }
    return bad;
}

/* ---- od_ec encoder, ported from libaom aom_dsp/entenc.c (32-bit window variant) ---- */
#define EC_PROB_SHIFT 6
#define EC_MIN_PROB 4
#define CDF_PROB_TOP 32768

typedef struct OdEcEnc {
    uint16_t *precarry; uint32_t cap, offs;
    uint32_t low; uint16_t rng; int16_t cnt;
} OdEcEnc;

static inline int ilog_nz(unsigned x) { return 32 - __builtin_clz(x); }

static inline void od_ec_enc_normalize(OdEcEnc *enc, uint32_t low, unsigned rng) {
    int c = enc->cnt;
    const int d = 16 - ilog_nz(rng);
    int s = c + d;
    if (s >= 0) {
        uint16_t *buf = enc->precarry;
        uint32_t offs = enc->offs;
        if (offs + 2 > enc->cap) {
            enc->cap = enc->cap * 2 + 64;
            buf = enc->precarry = realloc(buf, enc->cap * sizeof(*buf));
        }
        c += 16;
        unsigned m = (1u << c) - 1;
        if (s >= 8) {
            buf[offs++] = (uint16_t)(low >> c);
            low &= m;
            c -= 8;
            m >>= 8;
        }
        buf[offs++] = (uint16_t)(low >> c);
        s = c + d - 24;
        low &= m;
        enc->offs = offs;
    }
    enc->low = low << d;
    enc->rng = rng << d;
    enc->cnt = s;
}

/* fl/fh: inverse-CDF values bracketing symbol s; N = nsyms - 1 */
static inline void od_ec_encode_q15(OdEcEnc *enc, unsigned fl, unsigned fh, int s, int N) {
    uint32_t l = enc->low;
    unsigned r = enc->rng;
    if (fl < CDF_PROB_TOP) {
        const unsigned u = ((r >> 8) * (fl >> EC_PROB_SHIFT) >> (7 - EC_PROB_SHIFT)) +
                           EC_MIN_PROB * (N - (s - 1));
        const unsigned v = ((r >> 8) * (fh >> EC_PROB_SHIFT) >> (7 - EC_PROB_SHIFT)) +
                           EC_MIN_PROB * (N - (s + 0));
        l += r - u;
        r = u - v;
    } else {
        r -= ((r >> 8) * (fh >> EC_PROB_SHIFT) >> (7 - EC_PROB_SHIFT)) +
             EC_MIN_PROB * (N - (s + 0));
    }
    od_ec_enc_normalize(enc, l, r);
}

static inline void od_ec_encode_bool_q15(OdEcEnc *enc, int val, unsigned f) {
    uint32_t l = enc->low;
    unsigned r = enc->rng;
    unsigned v = ((r >> 8) * (f >> EC_PROB_SHIFT) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB;
    if (val) l += r - v;
    r = val ? v : r - v;
    od_ec_enc_normalize(enc, l, r);
}

static void od_ec_enc_reset(OdEcEnc *enc) {
    enc->offs = 0; enc->low = 0; enc->rng = 0x8000; enc->cnt = -9;
}

/* writes final bytes to out (must hold offs+4 bytes), returns size */
static uint32_t od_ec_enc_done(OdEcEnc *enc, uint8_t *out) {
    uint32_t l = enc->low;
    int c = enc->cnt;
    int s = 10;
    const uint32_t m = 0x3FFF;
    uint32_t e = ((l + m) & ~m) | (m + 1);
    s += c;
    uint32_t offs = enc->offs;
    if (offs + 4 > enc->cap) {
        enc->cap = offs + 64;
        enc->precarry = realloc(enc->precarry, enc->cap * sizeof(uint16_t));
    }
    uint16_t *buf = enc->precarry;
    if (s > 0) {
        uint32_t n = (1u << (c + 16)) - 1;
        do {
            buf[offs++] = (uint16_t)(e >> (c + 16));
            e &= n;
            s -= 8;
            c -= 8;
            n >>= 8;
        } while (s > 0);
    }
    unsigned carry = 0;
    for (uint32_t i = offs; i-- > 0;) {
        carry = buf[i] + carry;
        out[i] = (uint8_t)carry;
        carry >>= 8;
    }
    return offs;
}

/* CDF adaptation: dav1d msac.c / libaom update_cdf (same rate schedule) */
static inline void adapt_cdf(uint16_t *cdf, unsigned val, unsigned n_symbols) {
    const unsigned count = cdf[n_symbols];
    const unsigned rate = 4 + (count >> 4) + (n_symbols > 2);
    unsigned i;
    for (i = 0; i < val; i++) cdf[i] += (32768 - cdf[i]) >> rate;
    for (; i < n_symbols; i++) cdf[i] -= cdf[i] >> rate;
    cdf[n_symbols] = count + (count < 32);
}

static inline void enc_symbol(OdEcEnc *enc, uint16_t *cdf, unsigned v, unsigned n, int upd) {
    od_ec_encode_q15(enc, v > 0 ? cdf[v - 1] : CDF_PROB_TOP, cdf[v], v, n);
    if (upd) adapt_cdf(cdf, v, n);
}

static void encode_tile(const Tile *t, OdEcEnc *enc, uint8_t *out, uint32_t *out_sz) {
    uint16_t *const cdf = scratch;
    memcpy(cdf, t->snap, t->cdf_bytes);
    const int upd = !t->disable;
    od_ec_enc_reset(enc);
    const TraceOp *o = t->ops, *const e = t->ops + t->nops;
    for (; o < e; o++) {
        switch (o->kind) {
        case OP_ADAPT4: case OP_ADAPT8: case OP_ADAPT16:
            enc_symbol(enc, cdf + o->off, o->val, o->n, upd);
            break;
        case OP_BOOL_ADAPT: {
            uint16_t *c = cdf + o->off;
            od_ec_encode_bool_q15(enc, o->val, c[0]);
            if (upd) {
                const unsigned count = c[1];
                const int rate = 4 + (count >> 4);
                if (o->val) c[0] += (32768 - c[0]) >> rate;
                else c[0] -= c[0] >> rate;
                c[1] = count + (count < 32);
            }
            break;
        }
        case OP_BOOL_EQUI: od_ec_encode_bool_q15(enc, o->val, 16384); break;
        case OP_BOOL: od_ec_encode_bool_q15(enc, o->val, o->off); break;
        case OP_HI_TOK: {
            /* dav1d hi_tok = up to 4 chained 4-ary symbols on the same br CDF */
            unsigned rem = o->val - 3;
            for (int k = 0; k < 4; k++) {
                const unsigned sym = rem >= 3 && k < 3 ? 3 : rem;
                enc_symbol(enc, cdf + o->off, sym, 3, upd);
                if (sym < 3 || k == 3) break;
                rem -= 3;
            }
            break;
        }
        }
    }
    *out_sz = od_ec_enc_done(enc, out);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s trace.mstr [reps]\n", argv[0]); return 2; }
    const int reps = argc > 2 ? atoi(argv[2]) : 7;
    dav1d_init_cpu();
    const int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror(argv[1]); return 1; }
    struct stat st; fstat(fd, &st);
    const uint8_t *p = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    const uint8_t *const end = p + st.st_size;
    if (memcmp(p, "MSTR0001", 8)) { fprintf(stderr, "bad magic\n"); return 1; }
    p += 8;
    size_t ntiles = 0, cap = 64;
    Tile *tiles = malloc(cap * sizeof(Tile));
    uint64_t kind_cnt[8] = { 0 }, total_bytes = 0, max_sz = 0;
    while (p < end) {
        uint32_t h[7]; memcpy(h, p, 28); p += 28;
        if (h[0] != 0x454c4954) { fprintf(stderr, "bad tile magic\n"); return 1; }
        if (ntiles == cap) tiles = realloc(tiles, (cap *= 2) * sizeof(Tile));
        Tile *t = &tiles[ntiles++];
        memset(t, 0, sizeof(*t));
        t->seq = h[1]; t->frame = h[2]; t->row = h[3]; t->col = h[4];
        t->disable = h[5]; t->cdf_bytes = h[6];
        memcpy(&t->sz, p, 8); p += 8;
        t->data = p; p += t->sz;
        t->snap = (const uint16_t *)p; p += t->cdf_bytes;
        memcpy(&t->nops, p, 8); p += 8;
        t->ops = (const TraceOp *)p; p += t->nops * sizeof(TraceOp);
        if (t->cdf_bytes > sizeof(scratch)) { fprintf(stderr, "cdf too big\n"); return 1; }
        total_bytes += t->sz;
        if (t->sz > max_sz) max_sz = t->sz;
        for (uint64_t i = 0; i < t->nops; i++) {
            const unsigned k = t->ops[i].kind;
            if (k < 8) kind_cnt[k]++;
            if (t->ops[i].off == 0xffffffffu && k != OP_BOOL_EQUI && k != OP_BOOL) {
                fprintf(stderr, "op with unmapped cdf\n"); return 1;
            }
        }
    }
    uint64_t nops = 0;
    for (int k = 1; k < 8; k++) nops += kind_cnt[k];

    /* decode replay: check + time */
    uint64_t bad = 0;
    for (size_t i = 0; i < ntiles; i++) bad += decode_tile(&tiles[i], tiles[i].data, tiles[i].sz);
    uint64_t best_dec = UINT64_MAX;
    for (int r = 0; r < reps; r++) {
        const uint64_t t0 = now_ns();
        uint64_t b = 0;
        for (size_t i = 0; i < ntiles; i++) b += decode_tile(&tiles[i], tiles[i].data, tiles[i].sz);
        const uint64_t dt = now_ns() - t0;
        if (dt < best_dec) best_dec = dt;
        bad += b;
    }

    /* encode replay */
    OdEcEnc enc = { 0 };
    uint64_t best_enc = UINT64_MAX, enc_total = 0, enc_bad = 0;
    for (size_t i = 0; i < ntiles; i++) tiles[i].enc = malloc(2 * tiles[i].sz + 4 * tiles[i].nops / 8 + 1024);
    for (int r = 0; r < reps + 1; r++) {
        const uint64_t t0 = now_ns();
        for (size_t i = 0; i < ntiles; i++) encode_tile(&tiles[i], &enc, tiles[i].enc, &tiles[i].enc_sz);
        const uint64_t dt = now_ns() - t0;
        if (r && dt < best_enc) best_enc = dt;
    }
    int64_t max_tile_diff = 0;
    size_t identical = 0;
    for (size_t i = 0; i < ntiles; i++) {
        enc_total += tiles[i].enc_sz;
        identical += tiles[i].enc_sz == tiles[i].sz && !memcmp(tiles[i].enc, tiles[i].data, tiles[i].sz);
        enc_bad += decode_tile(&tiles[i], tiles[i].enc, tiles[i].enc_sz);
        const int64_t d = (int64_t)tiles[i].enc_sz - (int64_t)tiles[i].sz;
        if (llabs(d) > llabs(max_tile_diff)) max_tile_diff = d;
    }

    printf("{\"trace\":\"%s\",\"tiles\":%zu,\"native_payload_bytes\":%llu,"
           "\"ops\":%llu,\"adapt4\":%llu,\"adapt8\":%llu,\"adapt16\":%llu,\"bool_adapt\":%llu,"
           "\"bool_equi\":%llu,\"bool_fixed\":%llu,\"hi_tok\":%llu,"
           "\"decode_mismatches\":%llu,\"native_entropy_decode_ns\":%llu,"
           "\"encode_replay_bytes\":%llu,\"encode_replay_roundtrip_mismatches\":%llu,"
           "\"encode_replay_max_tile_diff\":%lld,\"encode_replay_bitexact_tiles\":%zu,\"native_entropy_encode_ns\":%llu,\"reps\":%d}\n",
           argv[1], ntiles, (unsigned long long)total_bytes, (unsigned long long)nops,
           (unsigned long long)kind_cnt[OP_ADAPT4], (unsigned long long)kind_cnt[OP_ADAPT8],
           (unsigned long long)kind_cnt[OP_ADAPT16], (unsigned long long)kind_cnt[OP_BOOL_ADAPT],
           (unsigned long long)kind_cnt[OP_BOOL_EQUI], (unsigned long long)kind_cnt[OP_BOOL],
           (unsigned long long)kind_cnt[OP_HI_TOK], (unsigned long long)bad,
           (unsigned long long)best_dec, (unsigned long long)enc_total,
           (unsigned long long)enc_bad, (long long)max_tile_diff, identical,
           (unsigned long long)best_enc, reps);
    return bad || enc_bad ? 3 : 0;
}
