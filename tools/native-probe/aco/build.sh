#!/bin/sh
# Builds aco_lift inside the pinned Mesa checkout (native-session/mesa, mesa-26.2.4) with the native-tools container.
set -e
M=/data/games/wt/native-session/mesa
D=$(cd "$(dirname "$0")" && pwd)
mkdir -p $M/src/amd/compiler/native
cp $D/aco_lift.cpp $M/src/amd/compiler/native/
if grep -q '^aco_lift = executable(' "$M/src/amd/compiler/meson.build"; then
  # Refresh the exception setting in an existing native-probe target only.
  sed -i "/^aco_lift = executable(/,/^)/s/cpp_args : \[cpp_args_aco\],/cpp_args : [cpp_args_aco, '-fexceptions'],/" "$M/src/amd/compiler/meson.build"
else
  cat "$D/meson.build.snippet" >> "$M/src/amd/compiler/meson.build"
fi
NT_DIR=$M /data/games/wt/native-session/nt ninja -C build src/amd/compiler/aco_lift
