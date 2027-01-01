# libopus in PriSm5

The decoder's files of libopus 1.5.2 (opus-1.5.2.tar.gz from downloads.xiph.org, SHA-256
65c1d2f78b9f2fb20082c38cbe47c951ad5839345876e46941612ee87f9a7ce1), unmodified: the sources a
decoder links and the headers they include. No encoder, multistream, SIMD or neural-network
(DRED, OSCE) files. `ds_opus.c` is PriSm5's own wrapper; it also
decodes packets of several streams (more than two channels), through `opus_decode_native`.
