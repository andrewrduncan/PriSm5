#!/usr/bin/env bash
# CI (Linux): the LLVM library the shader translator's listing reads AMD code with
# (crates/rdna/src/reenc/llvm_listing.rs opens libLLVM.so.22.1 or .21.1 at run time; the
# players' Mesa brings one). Ubuntu 22.04's own LLVM is older, so it comes from apt.llvm.org:
# the newest of 22 and 21 that the archive still carries.
set -euo pipefail
codename="$(. /etc/os-release && echo "$VERSION_CODENAME")"
curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key | sudo tee /etc/apt/trusted.gpg.d/apt.llvm.org.asc >/dev/null
for v in 22 21; do
  echo "deb http://apt.llvm.org/$codename/ llvm-toolchain-$codename-$v main" | sudo tee /etc/apt/sources.list.d/llvm.list >/dev/null
  sudo apt-get update -qq -o Dir::Etc::sourcelist=/etc/apt/sources.list.d/llvm.list -o Dir::Etc::sourceparts=- || continue
  if sudo apt-get install -y -qq "libllvm$v"; then
    ls /usr/lib/x86_64-linux-gnu/libLLVM* /usr/lib/llvm-$v/lib/libLLVM* 2>/dev/null || true
    echo "libLLVM $v installed"
    exit 0
  fi
done
echo "::error::no libllvm22 or libllvm21 from apt.llvm.org for $codename"
exit 1
