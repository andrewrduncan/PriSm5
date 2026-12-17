#!/bin/bash
# Profile-guided optimization of prism5 on Linux, on top of the release-lto profile (Windows:
# scripts/pgo.ps1). The recording threads' work is spread over hundreds of functions of a few
# percent each; which way their branches go and what is worth inlining is what a profile tells.
#   scripts/pgo-linux.sh gen     instrumented build, target/<triple>/release-pgo-gen/prism5; each run
#                                writes its counters when it ends in order (`shutdown`) to
#                                $LLVM_PROFILE_FILE, else to local-data/pgo/raw under the tree it
#                                was built in
#   scripts/pgo-linux.sh merge   local-data/pgo/raw/*.profraw -> local-data/pgo/merged.profdata
#   scripts/pgo-linux.sh use     optimized build, target/<triple>/release-pgo/prism5
# llvm-profdata (LLVM_PROFDATA, else the PATH's) must read the profiles of rustc's LLVM (`rustc -vV`).
# A profile names functions by their symbols, whose hashes come from cargo's unit of the package
# (its version, its flags): `merge` notes the instrumented build's, and `use` fails when its own
# differs, as it would go without a profile for all of prism5's code. Train on gameplay of more than
# one title, and again after a release's version change.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$root"
triple=x86_64-unknown-linux-gnu
pgo="$root/local-data/pgo"
raw="$pgo/raw"
merged="$pgo/merged.profdata"

# The hash of prism5's crate in a program's symbols.
unit() { nm "$1" | grep -oE 'Cs[0-9A-Za-z]+_6prism5' | sort | uniq -c | sort -rn | awk 'NR==1{print $2}'; }

case "${1:-}" in
  gen)
    mkdir -p "$raw"
    RUSTFLAGS="${RUSTFLAGS:-} -Cprofile-generate=$raw --cfg prism5_pgo_gen" cargo build --profile release-pgo-gen --target $triple -p prism5
    echo "instrumented: target/$triple/release-pgo-gen/prism5"
    ;;
  merge)
    files=("$raw"/*.profraw)
    [ -e "${files[0]}" ] || { echo "no .profraw files in $raw"; exit 2; }
    "${LLVM_PROFDATA:-llvm-profdata}" merge -o "$merged" "${files[@]}"
    unit "target/$triple/release-pgo-gen/prism5" > "$merged.unit"
    echo "merged ${#files[@]} file(s) into $merged ($(stat -c %s "$merged") bytes), functions of $(cat "$merged.unit")"
    ;;
  use)
    [ -f "$merged" ] || { echo "no $merged (merge first)"; exit 2; }
    RUSTFLAGS="${RUSTFLAGS:-} -Cprofile-use=$merged -Cllvm-args=-no-pgo-warn-mismatch" cargo build --profile release-pgo --target $triple -p prism5
    want="$(cat "$merged.unit")"; got="$(unit "target/$triple/release-pgo/prism5")"
    [ -n "$want" ] && [ "$want" = "$got" ] || { echo "the profile names the functions of '$want', this build is '$got': no profile for prism5's own code; train again"; exit 1; }
    echo "optimized: target/$triple/release-pgo/prism5"
    ;;
  *) echo "usage: scripts/pgo-linux.sh gen|merge|use"; exit 2 ;;
esac
