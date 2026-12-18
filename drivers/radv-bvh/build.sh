#!/bin/bash
# build.sh [PREFIX]: fetches Mesa's release tag, applies the patch beside this script and builds
# RADV only, into PREFIX (default ~/.local/share/prism5/radv-bvh). Nothing outside PREFIX and the
# work folder is written, and no root is needed. It ends with the line that makes one program use
# the driver.
#   WORK=DIR   sources and build files (default ~/.cache/prism5/radv-bvh; may be deleted afterwards)
#   HOST=1     build with this system's own tools instead of in a container
#   ENGINE=E   docker or podman (default: whichever is there, docker first)
#   BASE=IMAGE the image to build on: an apt distribution or a Fedora (default: this system's own
#              release on Fedora and its relatives, Bazzite too; ubuntu:26.04 elsewhere)
#   JOBS=N     processors to use (default all)
set -euo pipefail
TAG=mesa-26.2.4
COMMIT=96cb43121031992b85767f9c1be8f3f48e22b1d2
URL=https://gitlab.freedesktop.org/mesa/mesa.git
HERE=$(cd "$(dirname "$0")" && pwd)
PREFIX=$(realpath -m "${1:-$HOME/.local/share/prism5/radv-bvh}")
WORK=$(realpath -m "${WORK:-$HOME/.cache/prism5/radv-bvh}")
JOBS=${JOBS:-$(nproc)}
if [ -n "${HOST:-}" ]; then
  BASE=host
elif [ -z "${BASE:-}" ]; then
  BASE=$(. /etc/os-release; case " $ID ${ID_LIKE:-} " in *" fedora "*) echo "registry.fedoraproject.org/fedora:$VERSION_ID";; *) echo docker.io/library/ubuntu:26.04;; esac)
fi
# (One build folder for each way of building: meson keeps the prefix and the tools it was set up with.)
BUILDDIR=$WORK/build-$(printf %s "$TAG|$BASE|$PREFIX" | sha1sum | cut -c1-12)
mkdir -p "$PREFIX" "$BUILDDIR"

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
  S=$WORK/mesa B=$BUILDDIR P=$PREFIX J=$JOBS bash -ec "$BUILD"
else
  ENGINE=${ENGINE:-$(command -v docker >/dev/null && echo docker || echo podman)}
  command -v "$ENGINE" >/dev/null || { echo "neither docker nor podman is here; HOST=1 builds with this system's tools" >&2; exit 1; }
  FILE=Dockerfile; case "$BASE" in *fedora*) FILE=Dockerfile.fedora;; esac
  # (podman without root: the files written belong to the caller, and SELinux labels stay as they are.)
  case "$(basename "$ENGINE")" in podman*) AS=(--userns=keep-id --security-opt label=disable);; *) AS=(--cpus "$JOBS");; esac
  "$ENGINE" build -t prism5-radv-build --build-arg BASE="$BASE" - < "$HERE/$FILE"
  "$ENGINE" run --rm "${AS[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp -e S=/src -e B=/build -e P=/out -e J="$JOBS" \
    -v "$WORK/mesa:/src:ro" -v "$BUILDDIR:/build" -v "$PREFIX:/out" prism5-radv-build bash -ec "$BUILD"
fi
sed "s#@PREFIX@#$PREFIX#" "$HERE/radv-bvh.json.in" > "$PREFIX/radv-bvh.json"
echo "Built. For one program: VK_DRIVER_FILES=$PREFIX/radv-bvh.json PROGRAM"
