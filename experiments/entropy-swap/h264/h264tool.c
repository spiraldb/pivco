/*
 * h264tool: H.264 CABAC replay harness, CABAC encode replay and .pvst dumper.
 *
 * Built against the *unpatched* FFmpeg 7.1 build tree (with x86 inline asm enabled), so
 * get_cabac_inline / get_cabac_bypass / get_cabac_bypass_sign are exactly the ones the
 * real h264 decoder uses (x86/cabac.h, BRANCHLESS_GET_CABAC).
 *
 * usage: h264tool <log> <label> <dump_prefix|-> [reps]
 *   reads the recording-build log (see ffmpeg-patch/pvst_rec.c for the format),
 *   verifies decode replay, writes <dump_prefix>.{ctx,se,lvl}.pvst,
 *   runs the CABAC encode replay (size check + re-decode check),
 *   prints one JSON line with the measurements.
 */
#define UNCHECKED_BITSTREAM_READER 1 /* same as h264_cabac.c / h264dec.c */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include "libavcodec/cabac.h"
#include "libavcodec/cabac_functions.h"

#define PAD 64
#define TAIL 16 /* bytes past payload_len stored by the recorder */
enum { OP_CTX = 0, OP_BYPASS = 1, OP_TERM = 2, OP_BYPASS_SIGN = 3, OP_REINIT = 5 };

typedef struct {
    int32_t slice_type, frame_num, poc;
    uint32_t len;
    uint8_t states[1024];
    uint8_t *payload; /* len + PAD bytes, zero padded */
    uint64_t nops;
    uint16_t *ops;
    uint32_t native;   /* native payload bytes (see load_log) */
    uint32_t consumed; /* bytes consumed at end_of_slice (from replay) */
} Slice;

static Slice *slices;
static int nslices;

static double now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}

static void *xmalloc(size_t n) { void *p = malloc(n ? n : 1); if (!p) { perror("malloc"); exit(1); } return p; }

static void load_log(const char *path)
{
    FILE *f = fopen(path, "rb");
    int cap = 0;
    if (!f) { perror(path); exit(1); }
    for (;;) {
        uint32_t tag;
        Slice s;
        if (fread(&tag, 4, 1, f) != 1) break;
        if (tag != 0x31434c53) { fprintf(stderr, "bad tag\n"); exit(1); }
        if (fread(&s.slice_type, 4, 1, f) != 1 || fread(&s.frame_num, 4, 1, f) != 1 ||
            fread(&s.poc, 4, 1, f) != 1 || fread(&s.len, 4, 1, f) != 1 ||
            fread(s.states, 1, 1024, f) != 1024) exit(2);
        s.payload = xmalloc(s.len + PAD);
        memset(s.payload, 0, s.len + PAD);
        if (fread(s.payload, 1, s.len + TAIL, f) != s.len + TAIL) exit(2);
        /* native payload = CABAC bytes incl. the rbsp_stop_one_bit byte when ffmpeg's
         * size_bits excluded it (lone 0x80 byte right after bytestream_end) */
        s.native = s.len + (s.payload[s.len] == 0x80);
        if (fread(&s.nops, 8, 1, f) != 1) exit(2);
        s.ops = xmalloc(s.nops * 2 + 8);
        if (fread(s.ops, 2, s.nops, f) != s.nops) exit(2);
        s.consumed = 0;
        if (nslices == cap) { cap = cap ? cap * 2 : 256; slices = realloc(slices, cap * sizeof(Slice)); }
        slices[nslices++] = s;
    }
    fclose(f);
}

/* ------------------------------------------------------------------ */
/* Native decode replay: drive ffmpeg's CABAC engine with the recorded op sequence. */
static uint64_t replay_decode(const uint8_t *payload, uint32_t len, const uint8_t *init_states,
                              const uint16_t *ops, uint64_t nops, uint32_t *consumed)
{
    CABACContext c;
    uint8_t st[1024];
    uint64_t err = 0;
    memcpy(st, init_states, 1024);
    ff_init_cabac_decoder(&c, payload, len);
    for (uint64_t i = 0; i < nops; i++) {
        unsigned op = ops[i], b;
        switch (op >> 11) {
        case OP_CTX:
            b = get_cabac_inline(&c, st + (op & 1023));
            break;
        case OP_BYPASS:
            b = get_cabac_bypass(&c);
            break;
        case OP_BYPASS_SIGN:
            b = (unsigned)get_cabac_bypass_sign(&c, -1) >> 31;
            break;
        case OP_TERM: {
            int r = get_cabac_terminate(&c);
            b = r != 0;
            if (r && consumed) *consumed = r;
            break;
        }
        case OP_REINIT: {
            uint32_t off = ops[i + 1] | (uint32_t)ops[i + 2] << 16;
            i += 2;
            ff_init_cabac_decoder(&c, payload + off, len - off);
            continue;
        }
        default:
            abort();
        }
        if ((b ^ ((op >> 10) & 1)) && getenv("PVST_DEBUG"))
            fprintf(stderr, "mismatch op %llu/%llu kind %u ctx %u\n", (unsigned long long)i, (unsigned long long)nops, op >> 11, op & 1023);
        err += b ^ ((op >> 10) & 1);
    }
    return err;
}

/* ------------------------------------------------------------------ */
/* Native CABAC encoder (x264 x264_cabac_encode_decision_c algorithm). */
typedef struct {
    int low, range, queue, outstanding;
    uint8_t *start, *p;
} Enc;

static uint8_t lps_tab[64][4];
static uint8_t next_state[128][2];
static uint8_t renorm_shift[64];

static void init_tables(void)
{
    const uint8_t *lps = ff_h264_cabac_tables + H264_LPS_RANGE_OFFSET;
    const uint8_t *mlps = ff_h264_cabac_tables + H264_MLPS_STATE_OFFSET;
    for (int s = 0; s < 64; s++)
        for (int q = 0; q < 4; q++)
            lps_tab[s][q] = lps[q * 128 + 2 * s];
    for (int s = 0; s < 128; s++) {
        int mps = s & 1;
        next_state[s][mps] = mlps[128 + s];
        next_state[s][!mps] = mlps[127 - s];
    }
    for (int i = 0; i < 64; i++) {
        int r = i << 3, sh = 0;
        if (!r) { renorm_shift[i] = 6; continue; }
        while (r < 256) { r <<= 1; sh++; }
        renorm_shift[i] = sh;
    }
}

static inline void enc_putbyte(Enc *e)
{
    if (e->queue >= 0) {
        int out = e->low >> (e->queue + 10);
        e->low &= (0x400 << e->queue) - 1;
        e->queue -= 8;
        if ((out & 0xff) == 0xff) {
            e->outstanding++;
        } else {
            int carry = out >> 8;
            int n = e->outstanding;
            e->p[-1] += carry;
            while (n-- > 0) *e->p++ = carry - 1;
            *e->p++ = out;
            e->outstanding = 0;
        }
    }
}

static inline void enc_renorm(Enc *e)
{
    int sh = renorm_shift[e->range >> 3];
    e->range <<= sh;
    e->low <<= sh;
    e->queue += sh;
    enc_putbyte(e);
}

static inline void enc_init(Enc *e, uint8_t *buf)
{
    e->low = 0; e->range = 0x1FE; e->queue = -9; e->outstanding = 0;
    e->start = e->p = buf;
}

static inline void enc_decision(Enc *e, uint8_t *state, int b)
{
    int s = *state;
    int lps = lps_tab[s >> 1][(e->range >> 6) & 3];
    e->range -= lps;
    if (b != (s & 1)) {
        e->low += e->range;
        e->range = lps;
    }
    *state = next_state[s][b];
    enc_renorm(e);
}

static inline void enc_bypass(Enc *e, int b)
{
    e->low <<= 1;
    e->low += (-b) & e->range;
    e->queue += 1;
    enc_putbyte(e);
}

static inline void enc_terminate0(Enc *e)
{
    e->range -= 2;
    enc_renorm(e);
}

/* terminate bin = 1 followed by flush (x264_cabac_encode_flush, dither bit = 0) */
static inline void enc_flush(Enc *e)
{
    e->low += e->range - 2;
    e->low |= 1;
    e->low <<= 9;
    e->queue += 9;
    enc_putbyte(e);
    enc_putbyte(e);
    e->low <<= -e->queue;
    e->queue = 0;
    enc_putbyte(e);
    while (e->outstanding > 0) { *e->p++ = 0xff; e->outstanding--; }
}

/* returns encoded size; buf must have 1 byte of headroom before it */
static size_t replay_encode(uint8_t *buf, const Slice *s)
{
    Enc e;
    uint8_t st[1024];
    memcpy(st, s->states, 1024);
    enc_init(&e, buf);
    for (uint64_t i = 0; i < s->nops; i++) {
        unsigned op = s->ops[i], b = (op >> 10) & 1;
        switch (op >> 11) {
        case OP_CTX: enc_decision(&e, st + (op & 1023), b); break;
        case OP_BYPASS:
        case OP_BYPASS_SIGN: enc_bypass(&e, b); break;
        case OP_TERM:
            if (b) enc_flush(&e); else enc_terminate0(&e);
            break;
        case OP_REINIT: {
            /* I_PCM: after flush, copy the 384 PCM bytes (8-bit 4:2:0) and restart */
            uint32_t off = s->ops[i + 1] | (uint32_t)s->ops[i + 2] << 16;
            i += 2;
            memcpy(e.p, s->payload + off - 384, 384);
            e.p += 384;
            uint8_t *q = e.p;
            enc_init(&e, q);
            break;
        }
        }
    }
    return e.p - buf;
}

/* ------------------------------------------------------------------ */
/* .pvst writer */
typedef struct {
    char name[64];
    int kind;
    uint8_t *data;
    uint64_t len, cap; /* symbols (kind 0) or bits (kind 1) */
} Stream;

typedef struct {
    Stream st[1400];
    int n;
    int idx[2048]; /* name-hash-free: caller passes a key */
} UnitStreams;

static Stream *get_stream(UnitStreams *u, int key, const char *name, int kind)
{
    if (u->idx[key] < 0) {
        Stream *s = &u->st[u->n];
        snprintf(s->name, sizeof(s->name), "%s", name);
        s->kind = kind;
        s->len = 0;
        u->idx[key] = u->n++;
    }
    return &u->st[u->idx[key]];
}

static void put_sym(Stream *s, uint8_t v)
{
    if (s->len + 1 > s->cap) { s->cap = s->cap ? s->cap * 2 : 4096; s->data = realloc(s->data, s->cap); }
    s->data[s->len++] = v;
}

static void put_bit(Stream *s, int b)
{
    uint64_t byte = s->len >> 3;
    if (byte + 1 > s->cap) { s->cap = s->cap ? s->cap * 2 : 4096; s->data = realloc(s->data, s->cap); }
    if ((s->len & 7) == 0) s->data[byte] = 0;
    s->data[byte] |= (b & 1) << (s->len & 7);
    s->len++;
}

static void w32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void w64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void wstr(FILE *f, const char *s) { w32(f, strlen(s)); fwrite(s, 1, strlen(s), f); }

static void write_unit(FILE *f, const char *uname, uint64_t native, UnitStreams *u)
{
    wstr(f, uname);
    w64(f, native);
    w32(f, u->n);
    for (int i = 0; i < u->n; i++) {
        Stream *s = &u->st[i];
        wstr(f, s->name);
        fputc(s->kind, f);
        w64(f, s->len);
        fwrite(s->data, 1, s->kind ? (s->len + 7) / 8 : s->len, f);
    }
}

static void reset_unit(UnitStreams *u)
{
    for (int i = 0; i < u->n; i++) u->st[i].len = 0;
    u->n = 0;
    for (int i = 0; i < 2048; i++) u->idx[i] = -1;
}

/* syntax element groups by ffmpeg / spec ctxIdx */
static const char *se_name(int c)
{
#define R(a, b) (c >= (a) && c <= (b))
    if (R(0, 10) || R(14, 20) || R(27, 35)) return "mb_type";
    if (R(11, 13) || R(24, 26)) return "mb_skip";
    if (R(21, 23) || R(36, 39)) return "sub_mb_type";
    if (R(40, 46)) return "mvd_x";
    if (R(47, 53)) return "mvd_y";
    if (R(54, 59)) return "ref_idx";
    if (R(60, 63)) return "mb_qp_delta";
    if (R(64, 67)) return "intra_chroma_pred";
    if (c == 68) return "prev_intra_pred_flag";
    if (c == 69) return "rem_intra_pred";
    if (R(70, 72)) return "mb_field";
    if (R(73, 76)) return "cbp_luma";
    if (R(77, 84)) return "cbp_chroma";
    if (R(85, 104) || R(460, 483) || R(1012, 1023)) return "coded_block_flag";
    if (R(105, 165) || R(277, 337) || R(402, 416) || R(436, 450) || R(484, 571) ||
        R(660, 689) || R(718, 747) || R(776, 863)) return "significant_coeff";
    if (R(166, 226) || R(338, 398) || R(417, 425) || R(451, 459) || R(572, 659) ||
        R(690, 707) || R(748, 765) || R(864, 951)) return "last_significant";
    if (R(227, 275) || R(426, 435) || R(708, 717) || R(766, 775) || R(952, 1011))
        return "coeff_abs_level_m1";
    if (c == 276) return "end_of_slice";
    if (R(399, 401)) return "transform_8x8";
    return "other";
#undef R
}

static const char *se_list[] = { "mb_type", "mb_skip", "sub_mb_type", "mvd_x", "mvd_y", "ref_idx",
    "mb_qp_delta", "intra_chroma_pred", "prev_intra_pred_flag", "rem_intra_pred", "mb_field",
    "cbp_luma", "cbp_chroma", "coded_block_flag", "significant_coeff", "last_significant",
    "coeff_abs_level_m1", "end_of_slice", "transform_8x8", "other" };
static int se_id[1024];

static void init_se(void)
{
    for (int c = 0; c < 1024; c++) {
        const char *n = se_name(c);
        for (int k = 0; k < (int)(sizeof(se_list) / sizeof(*se_list)); k++)
            if (!strcmp(n, se_list[k])) se_id[c] = k;
    }
}

static UnitStreams U;

/* variant 0: ctx:<idx>; variant 1: se:<name>; variant 2: se + coeff_abs_level_minus1 as
 * symbols (lvl:abs:ctx<first-bin ctx>, value 0..14 = unary prefix, EG0 suffix stays in bypass) */
static void dump_variant(const char *path, int variant, uint64_t *symbols, uint64_t *raw_bits)
{
    FILE *f = fopen(path, "wb");
    char nm[64], uname[96];
    if (!f) { perror(path); exit(1); }
    fwrite("PVST0001", 1, 8, f);
    w32(f, nslices);
    *symbols = *raw_bits = 0;
    for (int si = 0; si < nslices; si++) {
        Slice *s = &slices[si];
        int lvl_active = 0, lvl_v = 0, lvl_ctx = 0;
        reset_unit(&U);
        for (uint64_t i = 0; i < s->nops; i++) {
            unsigned op = s->ops[i], kind = op >> 11, b = (op >> 10) & 1, c = op & 1023;
            Stream *st;
            if (kind == OP_REINIT) { i += 2; continue; }
            if (kind == OP_BYPASS || kind == OP_BYPASS_SIGN) {
                st = get_stream(&U, 2047, "bypass", 1);
                put_bit(st, b);
                continue;
            }
            if (kind == OP_TERM) c = 276;
            if (variant == 0) {
                if (kind == OP_TERM) st = get_stream(&U, 276, "ctx:term", 0);
                else { snprintf(nm, sizeof nm, "ctx:%u", c); st = get_stream(&U, c, nm, 0); }
                put_sym(st, b);
            } else if (variant == 1 || se_id[c] != 16) {
                snprintf(nm, sizeof nm, "se:%s", se_list[se_id[c]]);
                st = get_stream(&U, 1024 + se_id[c], nm, 0);
                put_sym(st, b);
            } else {
                /* coeff_abs_level_minus1 prefix -> one symbol */
                if (!lvl_active) {
                    lvl_ctx = c;
                    if (!b) {
                        lvl_v = 0;
                    } else {
                        lvl_active = 1;
                        lvl_v = 1;
                        continue;
                    }
                } else {
                    if (b) {
                        lvl_v++;
                        if (lvl_v < 14) continue;
                    }
                    lvl_active = 0;
                }
                snprintf(nm, sizeof nm, "lvl:abs:ctx%d", lvl_ctx);
                st = get_stream(&U, 1100 + lvl_ctx - 200, nm, 0);
                put_sym(st, lvl_v);
            }
        }
        if (lvl_active) { fprintf(stderr, "unterminated level\n"); exit(1); }
        for (int k = 0; k < U.n; k++) {
            if (U.st[k].kind) *raw_bits += U.st[k].len; else *symbols += U.st[k].len;
        }
        snprintf(uname, sizeof uname, "slice%d/frame_num%d/poc%d/type%d", si, s->frame_num, s->poc,
                 s->slice_type);
        write_unit(f, uname, s->native, &U);
    }
    fclose(f);
}

/* ------------------------------------------------------------------ */
static int cmp_d(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

int main(int argc, char **argv)
{
    int reps = argc > 4 ? atoi(argv[4]) : 9;
    uint64_t total_ops = 0, ctx_bins = 0, byp = 0, term = 0, native = 0, consumed = 0;
    double best_dec = 1e30, best_enc = 1e30, t;
    size_t enc_total = 0;
    uint8_t *encbuf;
    size_t maxlen = 0;

    if (argc < 4) {
        fprintf(stderr, "usage: %s log label dump_prefix|- [reps]\n", argv[0]);
        return 1;
    }
    init_tables();
    init_se();
    load_log(argv[1]);

    for (int i = 0; i < nslices; i++) {
        Slice *s = &slices[i];
        total_ops += s->nops;
        native += s->native;
        if (s->len > maxlen) maxlen = s->len;
        for (uint64_t k = 0; k < s->nops; k++) {
            unsigned kind = s->ops[k] >> 11;
            if (kind == OP_REINIT) { k += 2; continue; }
            if (kind == OP_CTX) ctx_bins++;
            else if (kind == OP_TERM) term++;
            else byp++;
        }
    }

    /* 1. verify decode replay */
    for (int i = 0; i < nslices; i++) {
        Slice *s = &slices[i];
        uint64_t e = replay_decode(s->payload, s->len, s->states, s->ops, s->nops, &s->consumed);
        if (e) { fprintf(stderr, "decode replay mismatch: slice %d, %llu bins\n", i, (unsigned long long)e); return 2; }
        consumed += s->consumed;
    }

    /* 2. timed decode replay */
    for (int r = 0; r < reps; r++) {
        uint64_t e = 0;
        t = now_ns();
        for (int i = 0; i < nslices; i++) {
            Slice *s = &slices[i];
            e += replay_decode(s->payload, s->len, s->states, s->ops, s->nops, NULL);
        }
        t = now_ns() - t;
        if (e) return 3;
        if (t < best_dec) best_dec = t;
    }

    /* 3. encode replay: size and re-decode check, then timing */
    encbuf = xmalloc(2 * maxlen + 4096 + PAD);
    {
        int bad = 0;
        for (int i = 0; i < nslices; i++) {
            Slice *s = &slices[i];
            size_t n;
            memset(encbuf, 0, 2 * maxlen + 4096 + PAD);
            n = replay_encode(encbuf + 1, s);
            enc_total += n;
            if (replay_decode(encbuf + 1, n, s->states, s->ops, s->nops, NULL)) bad++;
        }
        if (bad) { fprintf(stderr, "encode replay: %d slices do not re-decode\n", bad); return 4; }
    }
    for (int r = 0; r < reps; r++) {
        t = now_ns();
        for (int i = 0; i < nslices; i++) {
            encbuf[0] = 0;
            replay_encode(encbuf + 1, &slices[i]);
        }
        t = now_ns() - t;
        if (t < best_enc) best_enc = t;
    }

    /* 4. dumps */
    uint64_t sym[3] = { 0 }, raw[3] = { 0 };
    if (strcmp(argv[3], "-")) {
        static const char *suf[3] = { "ctx", "se", "lvl" };
        char p[1024];
        for (int v = 0; v < 3; v++) {
            snprintf(p, sizeof p, "%s.%s.pvst", argv[3], suf[v]);
            dump_variant(p, v, &sym[v], &raw[v]);
        }
    } else {
        dump_variant("/dev/null", 2, &sym[2], &raw[2]); /* symbol count of the lvl variant */
    }

    printf("{\"file\": \"%s\", \"units\": %d, \"native_payload_bytes\": %llu, "
           "\"native_consumed_bytes\": %llu, \"symbols\": %llu, \"raw_bits\": %llu, "
           "\"ctx_bins\": %llu, \"bypass_bins\": %llu, \"terminate_bins\": %llu, "
           "\"native_entropy_decode_ns\": %.0f, \"native_entropy_encode_ns\": %.0f, "
           "\"encode_replay_bytes\": %llu, \"lvl_variant_symbols\": %llu, \"reps\": %d}\n",
           argv[2], nslices, (unsigned long long)native, (unsigned long long)consumed,
           (unsigned long long)(ctx_bins + term), (unsigned long long)byp,
           (unsigned long long)ctx_bins, (unsigned long long)byp, (unsigned long long)term,
           best_dec, best_enc, (unsigned long long)enc_total, (unsigned long long)sym[2], reps);
    (void)total_ops;
    return 0;
}
