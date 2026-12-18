# The tools to build RADV (Mesa's Vulkan driver for AMD). The result needs a host with libraries at
# least as new as this image's: build with BASE=<your distribution> if yours is older.
ARG BASE=ubuntu:26.04
FROM ${BASE}
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git ca-certificates meson ninja-build pkg-config \
  python3-mako python3-yaml python3-packaging bison flex glslang-tools spirv-tools zlib1g-dev libzstd-dev libelf-dev libdrm-dev libudev-dev libexpat1-dev \
  libwayland-dev wayland-protocols libwayland-egl-backend-dev libdisplay-info-dev \
  libx11-dev libx11-xcb-dev libxext-dev libxfixes-dev libxshmfence-dev libxxf86vm-dev libxrandr-dev \
  libxcb1-dev libxcb-glx0-dev libxcb-dri3-dev libxcb-present-dev libxcb-sync-dev libxcb-xfixes0-dev libxcb-shm0-dev libxcb-randr0-dev libxcb-keysyms1-dev \
  && rm -rf /var/lib/apt/lists/*
