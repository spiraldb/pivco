/*
 * aactool: AAC (MP4 audio) Huffman replay harness, Huffman encode replay and .pvst dumper.
 *
 * Built against the stock FFmpeg 7.1 build: uses ffmpeg's own spectral / scalefactor VLC tables
 * (ff_vlc_spectral, ff_vlc_scalefactors, initialised by ff_aacdec_common_init_once) and
 * get_vlc2 / get_bits from libavcodec/get_bits.h.
 *
 * usage: aactool <aaclog> <label> <dump_prefix|-> [reps]
 *
 * Replay decode: for every raw_data_block, repositions the bit reader at the recorded bit
 * offsets of each scalefactor section and each spectral band and re-reads every codeword
 * (get_vlc2 with ffmpeg's tables), sign bits and escape bits in the recorded order, checking
 * each against the recording. It does not dequantise. Note: ffmpeg's real loop keeps one
 * OPEN_READER cache per band; here every read goes through get_vlc2/get_bits.
 * Encode replay: writes every recorded codeword with ff_aac_spectral_codes/bits,
 * ff_aac_scalefactor_code/bits and raw bits with put_bits; the bit total must equal the
 * recorded scalefactor+spectral bits.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include "libavcodec/get_bits.h"
#include "libavcodec/put_bits.h"
#include "libavcodec/aactab.h"
#include "libavcodec/aac/aacdec_tab.h"

enum { T_SF = 11, T_SIGN = 12, T_ESC = 13, T_SFRAW = 14, T_BAND = 15, T_SFSTART = 16 };

typedef struct { uint8_t type, nbits; uint32_t value; } __attribute__((packed)) Rec;
typedef struct {
    uint8_t *buf;
    uint32_t size, sf_bits, spec_bits;
    uint64_t n;
    Rec *r;
} Frame;

static Frame *fr;
static int nfr;

static double now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}

static void load(const char *path)
{
    FILE *f = fopen(path, "rb");
    int cap = 0;
    if (!f) { perror(path); exit(1); }
    for (;;) {
        uint32_t tag;
        Frame x;
        if (fread(&tag, 4, 1, f) != 1) break;
        if (tag != 0x31434141) { fprintf(stderr, "bad tag\n"); exit(1); }
        if (fread(&x.size, 4, 1, f) != 1) exit(2);
        x.buf = calloc(1, x.size + AV_INPUT_BUFFER_PADDING_SIZE);
        if (fread(x.buf, 1, x.size, f) != x.size) exit(2);
        if (fread(&x.sf_bits, 4, 1, f) != 1 || fread(&x.spec_bits, 4, 1, f) != 1 ||
            fread(&x.n, 8, 1, f) != 1) exit(2);
        x.r = malloc(x.n * sizeof(Rec) + 1);
        if (fread(x.r, sizeof(Rec), x.n, f) != x.n) exit(2);
        if (nfr == cap) { cap = cap ? cap * 2 : 1024; fr = realloc(fr, cap * sizeof(Frame)); }
        fr[nfr++] = x;
    }
    fclose(f);
}

/* returns number of mismatches */
static uint64_t replay_decode(const Frame *x)
{
    GetBitContext gb;
    uint64_t err = 0;
    const VLCElem *tab = NULL;
    int cbm1 = 0;
    init_get_bits8(&gb, x->buf, x->size);
    for (uint64_t i = 0; i < x->n; i++) {
        const Rec *r = &x->r[i];
        switch (r->type) {
        case T_SFSTART:
            gb.index = r->value;
            break;
        case T_SF:
            err += get_vlc2(&gb, ff_vlc_scalefactors, 7, 3) != (int)r->value;
            break;
        case T_SFRAW:
        case T_SIGN:
        case T_ESC:
            err += get_bits_long(&gb, r->nbits) != r->value;
            break;
        case T_BAND:
            gb.index = r->value;
            cbm1 = r->nbits - 1;
            tab = ff_vlc_spectral[cbm1];
            break;
        default: /* spectral codeword in codebook r->type + 1; compare ffmpeg's symbol */
            err += (uint16_t)get_vlc2(&gb, tab, 8, 2) != ff_aac_codebook_vector_idx[cbm1][r->value];
            break;
        }
    }
    return err;
}

static int encode(const Frame *x, uint8_t *out, int outsize)
{
    PutBitContext pb;
    init_put_bits(&pb, out, outsize);
    for (uint64_t i = 0; i < x->n; i++) {
        const Rec *r = &x->r[i];
        switch (r->type) {
        case T_SFSTART:
        case T_BAND:
            break;
        case T_SF:
            put_bits(&pb, ff_aac_scalefactor_bits[r->value], ff_aac_scalefactor_code[r->value]);
            break;
        case T_SFRAW:
        case T_SIGN:
        case T_ESC:
            put_bits(&pb, r->nbits, r->value);
            break;
        default:
            put_bits(&pb, ff_aac_spectral_bits[r->type][r->value], ff_aac_spectral_codes[r->type][r->value]);
            break;
        }
    }
    {
        int n = put_bits_count(&pb);
        flush_put_bits(&pb);
        return n;
    }
}

/* ---- pvst ---- */
typedef struct { const char *name; int kind; uint8_t *d; uint64_t len, cap; } St;
enum { S_CB1 = 0, S_CB11EXT = 11, S_SF, S_SFRAW, S_SIGN, S_ESC, NS };
static St st[NS];
static const char *snames[NS] = { "aac:cb1", "aac:cb2", "aac:cb3", "aac:cb4", "aac:cb5", "aac:cb6",
    "aac:cb7", "aac:cb8", "aac:cb9", "aac:cb10", "aac:cb11", "aac:cb11_ext", "aac:sf", "aac:sf_raw",
    "aac:sign", "aac:esc" };

static void grow(St *s, uint64_t bytes)
{
    if (bytes > s->cap) { s->cap = bytes * 2 + 4096; s->d = realloc(s->d, s->cap); }
}
static void sym(St *s, uint8_t v) { grow(s, s->len + 1); s->d[s->len++] = v; }
static void bits(St *s, int n, uint32_t v) /* MSB-first value -> LSB-first packed stream */
{
    for (int k = n - 1; k >= 0; k--) {
        grow(s, (s->len >> 3) + 1);
        if (!(s->len & 7)) s->d[s->len >> 3] = 0;
        s->d[s->len >> 3] |= ((v >> k) & 1) << (s->len & 7);
        s->len++;
    }
}
static void w32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void w64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void wstr(FILE *f, const char *s) { w32(f, strlen(s)); fwrite(s, 1, strlen(s), f); }

static void dump(const char *path, uint64_t *nsym, uint64_t *nraw)
{
    FILE *f = fopen(path, "wb");
    char un[64];
    for (int k = 0; k < NS; k++) { st[k].name = snames[k]; st[k].kind = (k == S_CB11EXT || k >= S_SFRAW); }
    if (!f) { perror(path); exit(1); }
    fwrite("PVST0001", 1, 8, f);
    w32(f, nfr);
    *nsym = *nraw = 0;
    for (int i = 0; i < nfr; i++) {
        const Frame *x = &fr[i];
        int used = 0;
        for (int k = 0; k < NS; k++) st[k].len = 0;
        for (uint64_t j = 0; j < x->n; j++) {
            const Rec *r = &x->r[j];
            switch (r->type) {
            case T_SFSTART: case T_BAND: break;
            case T_SF: sym(&st[S_SF], r->value); break;
            case T_SFRAW: bits(&st[S_SFRAW], r->nbits, r->value); break;
            case T_SIGN: bits(&st[S_SIGN], r->nbits, r->value); break;
            case T_ESC: bits(&st[S_ESC], r->nbits, r->value); break;
            default:
                if (r->type == 10 && r->value >= 255) {
                    sym(&st[10], 255);
                    bits(&st[S_CB11EXT], 6, r->value - 255);
                } else {
                    sym(&st[r->type], r->value);
                }
            }
        }
        for (int k = 0; k < NS; k++) if (st[k].len) used++;
        snprintf(un, sizeof un, "frame%d", i);
        wstr(f, un);
        w64(f, (x->sf_bits + x->spec_bits + 7) / 8);
        w32(f, used);
        for (int k = 0; k < NS; k++) {
            if (!st[k].len) continue;
            wstr(f, st[k].name);
            fputc(st[k].kind, f);
            w64(f, st[k].len);
            fwrite(st[k].d, 1, st[k].kind ? (st[k].len + 7) / 8 : st[k].len, f);
            if (st[k].kind) *nraw += st[k].len; else *nsym += st[k].len;
        }
    }
    fclose(f);
}

int main(int argc, char **argv)
{
    int reps = argc > 4 ? atoi(argv[4]) : 9;
    uint64_t native = 0, nat_bits = 0, enc_bits = 0, huff_syms = 0, rawb = 0, nsym = 0, nraw = 0;
    double best_dec = 1e30, best_enc = 1e30, t;
    uint8_t *out = malloc(1 << 20);
    if (argc < 4) { fprintf(stderr, "usage: aactool log label prefix|- [reps]\n"); return 1; }
    ff_aacdec_common_init_once();
    load(argv[1]);
    for (int i = 0; i < nfr; i++) {
        native += (fr[i].sf_bits + fr[i].spec_bits + 7) / 8;
        nat_bits += fr[i].sf_bits + fr[i].spec_bits;
        for (uint64_t j = 0; j < fr[i].n; j++) {
            int ty = fr[i].r[j].type;
            if (ty <= T_SF) huff_syms++;
            else if (ty == T_SIGN || ty == T_ESC || ty == T_SFRAW) rawb += fr[i].r[j].nbits;
            if (ty == 10 && fr[i].r[j].value >= 255) rawb += 6; /* aac:cb11_ext */
        }
        if (replay_decode(&fr[i])) { fprintf(stderr, "replay mismatch in frame %d\n", i); return 2; }
        enc_bits += encode(&fr[i], out, 1 << 20);
        if ((uint32_t)encode(&fr[i], out, 1 << 20) != fr[i].sf_bits + fr[i].spec_bits) {
            fprintf(stderr, "encode size mismatch frame %d: %d vs %u\n", i, encode(&fr[i], out, 1 << 20),
                    fr[i].sf_bits + fr[i].spec_bits);
            return 3;
        }
    }
    for (int r = 0; r < reps; r++) {
        uint64_t e = 0;
        t = now_ns();
        for (int i = 0; i < nfr; i++) e += replay_decode(&fr[i]);
        t = now_ns() - t;
        if (e) return 4;
        if (t < best_dec) best_dec = t;
        t = now_ns();
        for (int i = 0; i < nfr; i++) encode(&fr[i], out, 1 << 20);
        t = now_ns() - t;
        if (t < best_enc) best_enc = t;
    }
    if (strcmp(argv[3], "-")) {
        char p[1024];
        snprintf(p, sizeof p, "%s.pvst", argv[3]);
        dump(p, &nsym, &nraw);
    }
    printf("{\"file\": \"%s\", \"units\": %d, \"native_payload_bytes\": %llu, \"native_payload_bits\": %llu, "
           "\"symbols\": %llu, \"raw_bits\": %llu, \"huffman_codewords\": %llu, "
           "\"native_entropy_decode_ns\": %.0f, \"native_entropy_encode_ns\": %.0f, "
           "\"encode_replay_bits\": %llu, \"reps\": %d}\n",
           argv[2], nfr, (unsigned long long)native, (unsigned long long)nat_bits,
           (unsigned long long)huff_syms, (unsigned long long)rawb, (unsigned long long)huff_syms,
           best_dec, best_enc, (unsigned long long)enc_bits, reps);
    (void)nsym; (void)nraw;
    return 0;
}
