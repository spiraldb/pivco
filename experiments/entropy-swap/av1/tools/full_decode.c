/* Full dav1d decode time of an IVF file, single thread (n_threads=1, max_frame_delay=1),
 * best of N, input fully in memory, pictures released immediately (no output).
 * usage: full_decode <file.ivf> [reps] -> prints {"frames":..,"full_decode_ns":..} */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>
#include <time.h>
#include <dav1d/dav1d.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

static void nofree(const uint8_t *buf, void *cookie) { (void)buf; (void)cookie; }

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const int reps = argc > 2 ? atoi(argv[2]) : 7;
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    fseek(f, 0, SEEK_END); const long n = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *buf = malloc(n);
    if (fread(buf, 1, n, f) != (size_t)n) return 1;
    fclose(f);
    if (memcmp(buf, "DKIF", 4)) { fprintf(stderr, "not ivf\n"); return 1; }
    const unsigned hl = buf[6] | buf[7] << 8;
    size_t nfr = 0, cap = 1024;
    uint32_t *off = malloc(cap * 4), *sz = malloc(cap * 4);
    for (size_t p = hl; p + 12 <= (size_t)n;) {
        const uint32_t s = buf[p] | buf[p + 1] << 8 | buf[p + 2] << 16 | (uint32_t)buf[p + 3] << 24;
        if (nfr == cap) { cap *= 2; off = realloc(off, cap * 4); sz = realloc(sz, cap * 4); }
        off[nfr] = p + 12; sz[nfr++] = s;
        p += 12 + s;
    }
    uint64_t best = UINT64_MAX; int pics = 0;
    for (int r = 0; r < reps + 1; r++) {
        Dav1dSettings st; dav1d_default_settings(&st);
        st.n_threads = 1; st.max_frame_delay = 1;
        Dav1dContext *c;
        if (dav1d_open(&c, &st)) return 1;
        Dav1dPicture pic;
        pics = 0;
        const uint64_t t0 = now_ns();
        for (size_t i = 0; i < nfr; i++) {
            Dav1dData d;
            dav1d_data_wrap(&d, buf + off[i], sz[i], nofree, NULL);
            while (d.sz) {
                int res = dav1d_send_data(c, &d);
                if (res < 0 && res != DAV1D_ERR(EAGAIN)) { fprintf(stderr, "send err %d\n", res); return 1; }
                memset(&pic, 0, sizeof(pic));
                res = dav1d_get_picture(c, &pic);
                if (res == 0) { pics++; dav1d_picture_unref(&pic); }
                else if (res != DAV1D_ERR(EAGAIN)) { fprintf(stderr, "get err %d\n", res); return 1; }
            }
        }
        for (;;) {
            memset(&pic, 0, sizeof(pic));
            const int res = dav1d_get_picture(c, &pic);
            if (res == 0) { pics++; dav1d_picture_unref(&pic); } else break;
        }
        const uint64_t dt = now_ns() - t0;
        if (r && dt < best) best = dt;   /* first run is warm-up */
        dav1d_close(&c);
    }
    printf("{\"frames\":%d,\"full_decode_ns\":%llu}\n", pics, (unsigned long long)best);
    return 0;
}
