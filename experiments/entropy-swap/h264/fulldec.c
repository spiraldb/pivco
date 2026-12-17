/*
 * fulldec: whole-decoder driver for FFmpeg (single thread).
 *   fulldec <file> v|a <reps>     time full decode of the video (v) or audio (a) stream,
 *                                 packets preloaded in memory, best of <reps>; prints ns.
 * Built twice: against the stock build (timing) and, with -DRECORD, against the recording
 * build, where it enables the recorder only for its own decode (avformat_find_stream_info
 * decodes the first frames with a separate probe decoder, which must not be recorded).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>

#ifdef RECORD
extern int ff_pvst_h264_on, ff_pvst_aac_on;
#endif

static double now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}

int main(int argc, char **argv)
{
    AVFormatContext *fmt = NULL;
    AVPacket **pkts = NULL;
    int npkts = 0, cap = 0, si, reps;
    enum AVMediaType type;
    double best = 1e30;
    long long frames = 0;
#ifdef RECORD
    int rec_h264 = ff_pvst_h264_on, rec_aac = ff_pvst_aac_on;
    ff_pvst_h264_on = ff_pvst_aac_on = 0;
#endif

    if (argc < 4) { fprintf(stderr, "usage: fulldec file v|a reps\n"); return 1; }
    type = argv[2][0] == 'a' ? AVMEDIA_TYPE_AUDIO : AVMEDIA_TYPE_VIDEO;
    reps = atoi(argv[3]);
    av_log_set_level(AV_LOG_ERROR);
    if (avformat_open_input(&fmt, argv[1], NULL, NULL) < 0) return 2;
    if (avformat_find_stream_info(fmt, NULL) < 0) return 2;
    si = av_find_best_stream(fmt, type, -1, -1, NULL, 0);
    if (si < 0) { fprintf(stderr, "no such stream\n"); return 3; }
    for (;;) {
        AVPacket *p = av_packet_alloc();
        if (av_read_frame(fmt, p) < 0) { av_packet_free(&p); break; }
        if (p->stream_index != si) { av_packet_free(&p); continue; }
        if (npkts == cap) { cap = cap ? cap * 2 : 1024; pkts = realloc(pkts, cap * sizeof(*pkts)); }
        pkts[npkts++] = p;
    }
#ifdef RECORD
    ff_pvst_h264_on = rec_h264;
    ff_pvst_aac_on = rec_aac;
    reps = 1;
#endif
    for (int r = 0; r < reps; r++) {
        const AVCodec *dec = avcodec_find_decoder(fmt->streams[si]->codecpar->codec_id);
        AVCodecContext *c = avcodec_alloc_context3(dec);
        AVFrame *fr = av_frame_alloc();
        double t;
        avcodec_parameters_to_context(c, fmt->streams[si]->codecpar);
        c->thread_count = 1;
        c->thread_type = 0;
        if (avcodec_open2(c, dec, NULL) < 0) return 4;
        frames = 0;
        t = now_ns();
        for (int i = 0; i <= npkts; i++) {
            if (avcodec_send_packet(c, i < npkts ? pkts[i] : NULL) < 0) { fprintf(stderr, "send err pkt %d\n", i); }
            while (avcodec_receive_frame(c, fr) == 0) frames++;
        }
        t = now_ns() - t;
        if (t < best) best = t;
        av_frame_free(&fr);
        avcodec_free_context(&c);
    }
    printf("{\"packets\": %d, \"frames\": %lld, \"full_decode_ns\": %.0f}\n", npkts, frames, best);
    return 0;
}
