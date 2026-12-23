# AVC test stream

`avc-b-frames.h264` is a synthetic 96×54, 24-frame High Profile stream with
B-frames, two slices per frame, and three closed GOPs. The test source is
generated and contains no game assets.

```sh
ffmpeg -f lavfi -i 'testsrc2=size=96x54:rate=12' -frames:v 24 \
  -c:v libx264 -threads 1 -pix_fmt yuv420p -profile:v high \
  -x264-params 'aud=1:repeat-headers=1:keyint=8:min-keyint=8:scenecut=0:bframes=2:b-adapt=0:slices=2:weightp=2' \
  -f h264 avc-b-frames.h264
```
