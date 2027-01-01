/* Thin wrapper over libopus (BSD-3-Clause) for prism5: float output. One thread at a time: the
   decoder's scratch memory is one global block (build.rs, NONTHREADSAFE_PSEUDOSTACK), since it
   runs on the title's own threads, whose stacks can be 32 KiB. */
#include <opus.h>
#include <stdlib.h>
#include "src/opus_private.h"

#define MAX_CHANNELS 8
#define MAX_SAMPLES 5760 /* 120 ms at 48 kHz */

/* A decoder of up to 8 channels: `streams` Opus streams in each packet, the first `coupled` of
   them stereo, the rest mono. Output channel c is channel map[c] of the streams' laid end to end. */
typedef struct {
    int streams, coupled, channels;
    unsigned char map[MAX_CHANNELS];
    OpusDecoder* dec[MAX_CHANNELS];
    float pcm[MAX_SAMPLES * 2];
} DsOpus;

/* Channel mapping family 1 (RFC 7845, 5.1.1.2): streams, coupled streams, the channels' places. */
static const unsigned char FAMILY1[MAX_CHANNELS][2 + MAX_CHANNELS] = {
    {1, 0, 0}, {1, 1, 0, 1}, {2, 1, 0, 2, 1}, {2, 2, 0, 1, 2, 3}, {3, 2, 0, 4, 1, 2, 3},
    {4, 2, 0, 4, 1, 2, 3, 5}, {4, 3, 0, 4, 1, 2, 3, 5, 6}, {5, 3, 0, 6, 1, 2, 3, 4, 5, 7},
};

void ds_opus_free(void* d) {
    DsOpus* o = d;
    if (!o) return;
    for (int s = 0; s < o->streams; s++)
        if (o->dec[s]) opus_decoder_destroy(o->dec[s]);
    free(o);
}
/* Family 0: one stream of 1 or 2 channels; 1: FAMILY1; 255: a mono stream per channel. NULL for
   anything else, or a rate libopus refuses. */
void* ds_opus_new(int hz, int channels, int family) {
    if (channels < 1 || channels > MAX_CHANNELS || (family == 0 && channels > 2)) return 0;
    if (family != 0 && family != 1 && family != 255) return 0;
    DsOpus* o = calloc(1, sizeof *o);
    if (!o) return 0;
    o->channels = channels;
    o->streams = family == 255 ? channels : FAMILY1[channels - 1][0];
    o->coupled = family == 255 ? 0 : FAMILY1[channels - 1][1];
    for (int c = 0; c < channels; c++) o->map[c] = family == 255 ? c : FAMILY1[channels - 1][2 + c];
    for (int s = 0; s < o->streams; s++) {
        int err = 0;
        o->dec[s] = opus_decoder_create(hz, s < o->coupled ? 2 : 1, &err);
        if (err != OPUS_OK) {
            o->dec[s] = 0;
            ds_opus_free(o);
            return 0;
        }
    }
    return o;
}
void ds_opus_reset(void* d) {
    DsOpus* o = d;
    for (int s = 0; s < o->streams; s++) opus_decoder_ctl(o->dec[s], OPUS_RESET_STATE);
}
/* Samples per channel a packet holds, or a negative error. */
int ds_opus_samples(const unsigned char* packet, int len, int hz) {
    return opus_packet_get_nb_samples(packet, len, hz);
}
/* Decodes one packet; returns samples per channel, or a negative error. */
int ds_opus_decode(void* d, const unsigned char* packet, int len, float* pcm, int max_samples) {
    DsOpus* o = d;
    if (o->streams == 1) return opus_decode_float(o->dec[0], packet, len, pcm, max_samples, 0);
    int samples = 0;
    if (max_samples > MAX_SAMPLES) max_samples = MAX_SAMPLES;
    for (int s = 0; s < o->streams; s++) {
        /* (Every stream but the last says its own length within the packet.) */
        opus_int32 used = 0;
        int wide = s < o->coupled ? 2 : 1, base = s < o->coupled ? 2 * s : s + o->coupled;
        if (len <= 0) return OPUS_INVALID_PACKET;
        int n = opus_decode_native(o->dec[s], packet, len, o->pcm, max_samples, 0, s != o->streams - 1, &used, 0, NULL, 0);
        if (n <= 0) return n < 0 ? n : OPUS_INVALID_PACKET;
        if (s > 0 && n != samples) return OPUS_INVALID_PACKET;
        samples = n;
        packet += used;
        len -= used;
        for (int c = 0; c < o->channels; c++)
            if (o->map[c] >= base && o->map[c] < base + wide)
                for (int i = 0; i < n; i++) pcm[i * o->channels + c] = o->pcm[i * wide + o->map[c] - base];
    }
    return samples;
}
