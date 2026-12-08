#!/bin/bash
# Compiles every SPIR-V stage in DIR through gpu::hal::metal::shader (in process, Metal's own
# compiler) and checks each stage's argument buffer layout against Metal's reflection.
# Usage: run.sh <dir of .spv> (for example a DS_SPV_DUMP directory)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); repo=$(cd "$here/../../.." && pwd)
w=$(mktemp -d); trap 'rm -rf "$w"' EXIT
(cd "$repo" && METAL_SPV_IN="$1" METAL_OUT="$w" cargo test -q -p dsport compile_dumped_stages -- --nocapture 2>&1 | grep -E "^metal shaders|: ")
swiftc -O "$here/verify.swift" -o "$w/verify"
"$w/verify" "$w"
