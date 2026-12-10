#!/usr/bin/env bash
# CI (Linux): builds the SDL3 the game links against from the source the sdl3-src crate carries
# (the version the macOS game builds in statically, Cargo.lock) and installs it in /usr/local,
# for distributions that have no libsdl3-dev (Ubuntu 22.04, chosen for an older glibc: the
# package then runs on more systems). SDL loads X11, Wayland, PipeWire, PulseAudio and ALSA
# at run time, so the package's libSDL3 works with whichever the player's system has.
# Writes SDL_LICENSE (its LICENSE.txt, for the notices) to $GITHUB_ENV when there is one.
set -euo pipefail
sudo apt-get update -qq
sudo apt-get install -y -qq build-essential cmake ninja-build pkg-config \
  libasound2-dev libpulse-dev libpipewire-0.3-dev libjack-dev libsndio-dev \
  libx11-dev libxext-dev libxrandr-dev libxcursor-dev libxfixes-dev libxi-dev libxss-dev libxtst-dev \
  libxkbcommon-dev libdrm-dev libgbm-dev libgl1-mesa-dev libgles2-mesa-dev libegl1-mesa-dev \
  libwayland-dev libdecor-0-dev libdbus-1-dev libibus-1.0-dev libudev-dev liburing-dev
cargo fetch --locked
src="$(ls -d "${CARGO_HOME:-$HOME/.cargo}"/registry/src/*/sdl3-src-*/SDL | sort -V | tail -1)"
echo "SDL3 from $src"
build="${RUNNER_TEMP:-/tmp}/sdl3-build"
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local \
  -DSDL_SHARED=ON -DSDL_STATIC=OFF -DSDL_TESTS=OFF -DSDL_EXAMPLES=OFF -DSDL_INSTALL_TESTS=OFF
cmake --build "$build"
sudo cmake --install "$build"
sudo ldconfig
pkg-config --modversion sdl3
if [ -n "${GITHUB_ENV:-}" ]; then echo "SDL_LICENSE=$src/LICENSE.txt" >> "$GITHUB_ENV"; fi
