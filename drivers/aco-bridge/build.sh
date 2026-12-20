#!/bin/bash
# build.sh [PREFIX]: builds libprism_aco.so, the native backend's ACO bridge, from the pinned Mesa
# release (the same pin as drivers/radv-bvh) into PREFIX/lib (default ~/.local/share/prism5/aco-bridge),
# with PREFIX/build-id naming exactly what went in. No root; nothing outside PREFIX and WORK is written.
#   LIFT=FILE  the lift source (default: tools/native-probe/aco/aco_lift.cpp of this checkout)
#   WORK=DIR   Mesa sources and build files (default ~/.cache/prism5/aco-bridge)
#   HOST=1     build with this system's own tools instead of in a container
#   ENGINE=E   docker or podman (default: whichever is there, docker first)
#   JOBS=N     processors to use (default all)
set -euo pipefail
TAG=mesa-26.2.4
COMMIT=96cb43121031992b85767f9c1be8f3f48e22b1d2
URL=https://gitlab.freedesktop.org/mesa/mesa.git
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
PREFIX=$(realpath -m "${1:-$HOME/.local/share/prism5/aco-bridge}")
WORK=$(realpath -m "${WORK:-$HOME/.cache/prism5/aco-bridge}")
LIFT=$(realpath -m "${LIFT:-$REPO/tools/native-probe/aco/aco_lift.cpp}")
JOBS=${JOBS:-$(nproc)}
[ -f "$LIFT" ] || { echo "no lift source at $LIFT (LIFT=FILE)" >&2; exit 1; }
BASE=${HOST:+host}; BASE=${BASE:-docker.io/library/ubuntu:26.04}
BUILDDIR=$WORK/build-$(printf %s "$TAG|$BASE" | sha1sum | cut -c1-12)
mkdir -p "$PREFIX/lib" "$BUILDDIR"

[ -d "$WORK/mesa/.git" ] || git clone --depth 1 --branch "$TAG" "$URL" "$WORK/mesa"
[ "$(git -C "$WORK/mesa" rev-parse HEAD)" = "$COMMIT" ] || { echo "$WORK/mesa is not $TAG ($COMMIT)" >&2; exit 1; }
git -C "$WORK/mesa" checkout -q --force "$COMMIT"
git -C "$WORK/mesa" clean -qfd
for p in "$HERE"/*.patch; do [ -e "$p" ] && git -C "$WORK/mesa" apply "$p"; done
# The build id: Mesa tag, and the hashes of the lift, the wrapper and the patches.
ID="$TAG+$(cat "$LIFT" "$HERE/prism_aco.cpp" "$HERE/prism_aco.h" "$HERE/meson.build.snippet" $(ls "$HERE"/*.patch 2>/dev/null) | sha256sum | cut -c1-16)"
D=$WORK/mesa/src/amd/compiler/prism
mkdir -p "$D"
cp "$HERE/prism_aco.cpp" "$HERE/prism_aco.h" "$D/"
cp "$LIFT" "$D/aco_lift.cpp"
sed "s/@BUILD_ID@/$ID/" "$HERE/meson.build.snippet" >> "$WORK/mesa/src/amd/compiler/meson.build"

BUILD='
  [ -f "$B/build.ninja" ] || meson setup "$B" "$S" --libdir=lib --buildtype=release -Db_ndebug=true \
    -Dvulkan-drivers=amd -Dgallium-drivers= -Dllvm=disabled -Dplatforms= -Dopengl=false -Dglx=disabled \
    -Degl=disabled -Dgbm=disabled -Dgles1=disabled -Dgles2=disabled -Dvideo-codecs= -Dvulkan-layers= -Dtools= -Dbuild-tests=false
  ninja -C "$B" -j "$J" src/amd/compiler/libprism_aco.so'
if [ -n "${HOST:-}" ]; then
  S=$WORK/mesa B=$BUILDDIR J=$JOBS bash -ec "$BUILD"
else
  ENGINE=${ENGINE:-$(command -v docker >/dev/null && echo docker || echo podman)}
  case "$(basename "$ENGINE")" in podman*) AS=(--userns=keep-id --security-opt label=disable);; *) AS=(--cpus "$JOBS");; esac
  "$ENGINE" build -q -t prism5-radv-build --build-arg BASE="$BASE" - < "$REPO/drivers/radv-bvh/Dockerfile" >/dev/null
  "$ENGINE" run --rm "${AS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp -e S=/src -e B=/build -e J="$JOBS" \
    -v "$WORK/mesa:/src:ro" -v "$BUILDDIR:/build" prism5-radv-build bash -ec "$BUILD"
fi
cp "$BUILDDIR/src/amd/compiler/libprism_aco.so" "$PREFIX/lib/libprism_aco.so.tmp"
mv "$PREFIX/lib/libprism_aco.so.tmp" "$PREFIX/lib/libprism_aco.so"
echo "$ID" > "$PREFIX/build-id"
echo "Built $PREFIX/lib/libprism_aco.so ($ID). Use: DS_NATIVE_ACO=$PREFIX/lib/libprism_aco.so"
