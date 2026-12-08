#!/bin/bash
# GPU check of rdna's vertex-to-mesh conversion (rdna::translate::mesh): draws a vertex stage
# through Metal's vertex pipeline and as the generated mesh stage, for lists, strips, fans,
# 16/32-bit indices, offsets and instancing, and compares coverage and values pixel by pixel.
# Needs the Vulkan SDK's glslangValidator and spirv-cross on PATH (or VULKAN_SDK_BIN) and Xcode.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); repo=$(cd "$here/../../.." && pwd)
bin=${VULKAN_SDK_BIN:-}; [ -n "$bin" ] && export PATH="$bin:$PATH"
w=$(mktemp -d); trap 'rm -rf "$w"' EXIT
mkdir "$w/vs" "$w/mesh"
glslangValidator -V --target-env vulkan1.3 "$here/vs.vert" -o "$w/vs/vs.spv" >/dev/null
glslangValidator -V --target-env vulkan1.3 "$here/ref.frag" -o "$w/ref.spv" >/dev/null
glslangValidator -V --target-env vulkan1.3 "$here/mesh.frag" -o "$w/meshfs.spv" >/dev/null
(cd "$repo" && MESH_SPV_IN="$w/vs" MESH_SPV_OUT="$w/mesh" cargo test -q -p rdna convert_dumped_vertex_stages -- --nocapture 2>&1 | grep "mesh conversions")
spirv-val --target-env vulkan1.3 "$w/mesh/vs.spv"
for p in "vs/vs.spv vs" "ref.spv ref" "meshfs.spv meshfs" "mesh/vs.spv mesh"; do
  set -- $p; spirv-cross --msl --msl-version 30100 "$w/$1" --output "$w/$2.metal"
done
swiftc -O "$here/harness.swift" -o "$w/harness"
"$w/harness" "$w"
