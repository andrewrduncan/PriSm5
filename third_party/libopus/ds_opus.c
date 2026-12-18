/* Thin wrapper over libopus (BSD-3-Clause) for prism5: float output. One thread at a time: the
   decoder's scratch memory is one global block (build.rs, NONTHREADSAFE_PSEUDOSTACK), since it
   runs on the title's own threads, whose stacks can be 32 KiB. */
#include <opus.h>

void* ds_opus_new(int hz, int channels) {
    int err = 0;
    OpusDecoder* d = opus_decoder_create(hz, channels, &err);
    return err == OPUS_OK ? d : 0;
}
void ds_opus_free(void* d) { opus_decoder_destroy((OpusDecoder*)d); }
void ds_opus_reset(void* d) { opus_decoder_ctl((OpusDecoder*)d, OPUS_RESET_STATE); }
/* Samples per channel a packet holds, or a negative error. */
int ds_opus_samples(const unsigned char* packet, int len, int hz) {
    return opus_packet_get_nb_samples(packet, len, hz);
}
/* Decodes one packet; returns samples per channel, or a negative error. */
int ds_opus_decode(void* d, const unsigned char* packet, int len, float* pcm, int max_samples) {
    return opus_decode_float((OpusDecoder*)d, packet, len, pcm, max_samples, 0);
}
