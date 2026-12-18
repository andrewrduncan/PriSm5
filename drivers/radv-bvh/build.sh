#!/bin/bash
# build.sh [PREFIX]: fetches Mesa's release tag, applies the patch beside this script and builds
# RADV only, into PREFIX (default ~/.local/share/prism5/radv-bvh). Nothing outside PREFIX and the
# work folder is written, and no root is needed. It ends with the line that makes one program use
# the driver.
#   WORK=DIR   sources and build files (default ~/.cache/prism5/radv-bvh; may be deleted afterwards)
#   HOST=1     build with this system's own tools instead of in docker
#   BASE=IMAGE the docker image to build on (default ubuntu:26.04; an apt distribution)
#   JOBS=N     processors to use (default all)
set -euo pipefail
TAG=mesa-26.2.4
COMMIT=96cb43121031992b85767f9c1be8f3f48e22b1d2
URL=https://gitlab.freedesktop.org/mesa/mesa.git
HERE=$(cd "$(dirname "$0")" && pwd)
PREFIX=$(realpath -m "${1:-$HOME/.local/share/prism5/radv-bvh}")
WORK=$(realpath -m "${WORK:-$HOME/.cache/prism5/radv-bvh}")
JOBS=${JOBS:-$(nproc)}
mkdir -p "$PREFIX" "$WORK/build"

[ -d "$WORK/mesa/.git" ] || git clone --depth 1 --branch "$TAG" "$URL" "$WORK/mesa"
[ "$(git -C "$WORK/mesa" rev-parse HEAD)" = "$COMMIT" ] || { echo "$WORK/mesa is not $TAG ($COMMIT)" >&2; exit 1; }
git -C "$WORK/mesa" checkout -q --force "$COMMIT"
git -C "$WORK/mesa" clean -qfd
git -C "$WORK/mesa" apply "$HERE"/*.patch

BUILD='
  [ -f "$B/build.ninja" ] || meson setup "$B" "$S" --prefix="$P" --libdir=lib --buildtype=release -Db_ndebug=true \
    -Dvulkan-drivers=amd -Dgallium-drivers= -Dllvm=disabled -Dplatforms=x11,wayland -Dopengl=false -Dglx=disabled \
    -Degl=disabled -Dgbm=disabled -Dgles1=disabled -Dgles2=disabled -Dvideo-codecs=all -Dvulkan-layers= -Dtools= -Dbuild-tests=false
  ninja -C "$B" -j "$J" && meson install -C "$B" --no-rebuild >/dev/null'
if [ -n "${HOST:-}" ]; then
  S=$WORK/mesa B=$WORK/build P=$PREFIX J=$JOBS bash -ec "$BUILD"
else
  docker build -t prism5-radv-build --build-arg BASE="${BASE:-ubuntu:26.04}" - < "$HERE/Dockerfile"
  docker run --rm --cpus "$JOBS" -u "$(id -u):$(id -g)" -e HOME=/tmp -e S=/src -e B=/build -e P=/out -e J="$JOBS" \
    -v "$WORK/mesa:/src:ro" -v "$WORK/build:/build" -v "$PREFIX:/out" prism5-radv-build bash -ec "$BUILD"
fi
sed "s#@PREFIX@#$PREFIX#" "$HERE/radv-bvh.json.in" > "$PREFIX/radv-bvh.json"
echo "Built. For one program: VK_DRIVER_FILES=$PREFIX/radv-bvh.json PROGRAM"
