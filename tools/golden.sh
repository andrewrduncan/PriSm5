#!/bin/bash
# The reorganisation's golden checks (ARCH-SPEC M0; overhaul/M0/PLAN.md).
#
#   golden.sh tierA <prism5> <game folder> <out dir> [dispatch corpus dir]
#       Deterministic checks, no play: --conformance, --translation-corpus, and --run-dispatch
#       over a request corpus. Takes /data/games/gpu.lock unless GPU_LOCKED=1. The suites
#       (cargo test) run separately in the build container; put their summary in <out>/tests.txt.
#   golden.sh collect <run dir>                 -> counters on stdout ("name value" lines)
#   golden.sh band <counters>...                -> min/max per counter of three or more baseline runs
#   golden.sh compare <golden dir> <new dir>    -> tier A diffs, then counters against the band;
#                                                  exit 1 on any difference
#
# Run dirs are the stw.sh / proof-route ones (prism5.log inside). Counters are per-flip and
# per-second rates from the last 'Linux heartbeat' line, and the run's fps line where present;
# GOLDEN_WIDEN (0.10) widens a band on each side by that share of its value.
set -euo pipefail
cmd=${1:?usage: golden.sh tierA|collect|band|compare ...}; shift

tierA() {
    local bin=${1:?prism5} app=${2:?game folder} out=${3:?out dir} corpus=${4:-}
    mkdir -p "$out"
    local run=(nice -n 19 "$bin" --app "$app")
    if [ "${GPU_LOCKED:-0}" != 1 ]; then exec 9>/data/games/gpu.lock; flock 9; fi
    "${run[@]}" --translation-corpus "$out/corpus.txt" >"$out/corpus.log" 2>&1 || echo "translation corpus: exit $?" >>"$out/errors.txt"
    "${run[@]}" --conformance >"$out/conformance.log" 2>&1 || echo "conformance: exit $?" >>"$out/errors.txt"
    # (Result lines only, without times.)
    grep -E '(PASS|FAIL|pass|fail|mismatch|ok)' "$out/conformance.log" | sed -E 's/^\[[ 0-9.]+\]\[[^]]*\] //; s/[0-9.]+ ?(ms|us|s)\b/T/g' | sort >"$out/conformance.txt" || true
    if [ -n "$corpus" ]; then
        "${run[@]}" --run-dispatch "$corpus" >"$out/dispatch.log" 2>&1 || echo "run-dispatch: exit $?" >>"$out/errors.txt"
        # (Output buffers' hashes per request, as rundispatch writes them beside each request.)
        find "$corpus" -name '*.out*' -type f -print0 | sort -z | xargs -0r sha256sum | sed "s#$corpus/##" >"$out/dispatch.txt"
    fi
    echo "tier A done: $out"; ls -l "$out"
}

collect() {
    local dir=${1:?run dir}
    python3 - "$dir" <<'PY'
import re, sys, pathlib
d = pathlib.Path(sys.argv[1])
log = (d / "prism5.log").read_text(errors="replace")
beats = [l for l in log.splitlines() if "Linux heartbeat:" in l]
if not beats:
    sys.exit("no heartbeat line in " + str(d / "prism5.log"))
last = beats[-1]
secs = float(re.search(r"heartbeat: (\d+)s", last).group(1))
kv = {k: float(v) for k, v in re.findall(r"(\w+)=([0-9.]+)", last)}
flips = max(kv.get("flips", 0), 1)
out = {"flips_per_s": kv.get("flips", 0) / secs}
for k in ("submits", "draws", "dispatches"):
    if k in kv: out[k + "_per_flip"] = kv[k] / flips
for k in ("recovered_faults", "direct_faults", "kernel_io_retries"):
    if k in kv: out[k] = kv[k]
# The pacing line: graphics CP lag.
lag = re.findall(r"graphics CP lag: ([0-9.]+) ms mean, ([0-9.]+) ms max", log)
if lag:
    out["cp_lag_mean_ms"], out["cp_lag_max_ms"] = map(float, lag[-1])
# stw.sh's summary line (beside the run dir) when present.
for f in list(d.glob("*.out")) + list(d.glob("summary*.txt")):
    m = re.search(r"([0-9.]+) fps", f.read_text(errors="replace"))
    if m: out["fps"] = float(m.group(1))
for k in sorted(out):
    print(f"{k} {out[k]:.6g}")
PY
}

band() {
    python3 - "$@" <<'PY'
import sys
vals = {}
for f in sys.argv[1:]:
    for line in open(f):
        k, v = line.split()
        vals.setdefault(k, []).append(float(v))
for k in sorted(vals):
    v = vals[k]
    print(f"{k} {min(v):.6g} {max(v):.6g} {len(v)}")
PY
}

compare() {
    local g=${1:?golden dir} n=${2:?new dir} bad=0
    for f in corpus.txt conformance.txt dispatch.txt tests.txt; do
        [ -f "$g/$f" ] || continue
        if [ ! -f "$n/$f" ]; then echo "MISSING $f"; bad=1; continue; fi
        if ! cmp -s "$g/$f" "$n/$f"; then
            echo "DIFF $f: $(diff "$g/$f" "$n/$f" | grep -c '^[<>]') lines"; diff "$g/$f" "$n/$f" | head -20; bad=1
        else
            echo "same $f ($(wc -l <"$g/$f") lines)"
        fi
    done
    for b in "$g"/band-*.txt; do
        [ -f "$b" ] || continue
        local t=${b##*/band-}; t=${t%.txt}
        for c in "$n"/counters-"$t"*.txt; do
            [ -f "$c" ] || continue
            python3 - "$b" "$c" "${GOLDEN_WIDEN:-0.10}" <<'PY' || bad=1
import sys
band = {l.split()[0]: tuple(map(float, l.split()[1:3])) for l in open(sys.argv[1])}
w = float(sys.argv[3]); out = 0
for line in open(sys.argv[2]):
    k, v = line.split(); v = float(v)
    if k not in band: continue
    lo, hi = band[k]; pad = w * max(abs(lo), abs(hi))
    ok = lo - pad <= v <= hi + pad
    print(f"{'  in' if ok else 'OUT '} {sys.argv[2].rsplit('/',1)[-1]} {k} {v:.6g} band [{lo:.6g}, {hi:.6g}]")
    out |= not ok
sys.exit(out)
PY
        done
    done
    [ $bad = 0 ] && echo "golden: PASS" || { echo "golden: FAIL"; exit 1; }
}

case $cmd in
    tierA) tierA "$@" ;;
    collect) collect "$@" ;;
    band) band "$@" ;;
    compare) compare "$@" ;;
    *) echo "unknown subcommand $cmd" >&2; exit 2 ;;
esac
