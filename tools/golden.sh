#!/bin/bash
# The reorganisation's golden checks (ARCH-SPEC M0; overhaul/M0/PLAN.md).
#
#   golden.sh tierA <prism5> <game folder> <out dir> [dispatch corpus dir]
#       Deterministic checks, no play: --conformance, --translation-corpus, and a dispatch
#       corpus with an executable run.sh. Takes /data/games/gpu.lock unless GPU_LOCKED=1. The suites
#       (cargo test) run separately in the build container; put their summary in <out>/tests.txt.
#       A corpus with its own run.sh takes the lock itself: do not call tierA with a corpus from
#       inside an outer flock.
#   golden.sh collect <run dir>                 -> counters on stdout ("name value" lines)
#   golden.sh band <counters>...                -> min/max per counter of three or more baseline runs
#   golden.sh compare <golden dir> <new dir>    -> tier A diffs, then counters against the band;
#                                                  exit 1 on any difference
#       A same-run log beside counters-NAME.txt as counters-NAME.prism5.log
#       may prove a translation-related upper max-frame exception.
#   golden.sh replay [--require-ab] <replay log> [candidate log]
#       Packet diagnostics; --require-ab requires one interleaved A/B session. Work/HAL diagnostic only.
#
# Run dirs are the stw.sh / proof-route ones (prism5.log inside). Counters are per-flip and
# per-second rates from the last 'Linux heartbeat' line, and the run's fps line where present;
# GOLDEN_WIDEN (0.10) widens a band on each side by that share of its value (rare events per
# thousand flips: by at least 2). The front end's last diagnostics block adds the CP counters
# (held runs, runs and label waits gone past, parallel runs, stale stretches, end-of-pipe labels).
set -euo pipefail
cmd=${1:?usage: golden.sh tierA|collect|band|compare|replay ...}; shift

tierA() {
    local bin=${1:?prism5} app=${2:?game folder} out=${3:?out dir} corpus=${4:-}
    mkdir -p "$out"
    for f in corpus.txt conformance.txt dispatch.txt dispatch-run errors.txt tierA.complete; do
        if [ -e "$out/$f" ]; then echo "Use a fresh tier A output directory: $out/$f" >&2; return 1; fi
    done
    local run=(nice -n 19 "$bin" --app "$app")
    if [ -n "$corpus" ]; then
        # --run-dispatch is a request server: it waits for a stop file and
        # consumes requests. A fixture runner owns termination and the output
        # manifest; invoking that server directly here would hang the GPU lock.
        if [ ! -x "$corpus/run.sh" ]; then
            echo "Dispatch corpus requires an executable run.sh: $corpus" >&2
            return 1
        fi
        # (A corpus with its own runner, overhaul/M0/corpus/dispatch: it prints the memory hashes;
        # it takes the GPU lock itself, so before ours.)
        if [ "${GPU_LOCKED:-0}" = 1 ]; then echo "Dispatch runner requires its own GPU lock" >&2; return 1; fi
        "$corpus/run.sh" "$bin" "$out/dispatch-run" >"$out/dispatch.log" 2>&1
        test -s "$out/dispatch-run"
        if grep -qvE '^[^[:space:]]+ [0-9a-f]{64}$' "$out/dispatch-run"; then
            echo "Dispatch runner reported an invalid result" >&2; return 1
        fi
        if [ -n "$(awk '{print $1}' "$out/dispatch-run" | sort | uniq -d)" ]; then
            echo "Dispatch runner reported duplicate fixture names" >&2; return 1
        fi
        # The current reference runner lists its fixtures in env.txt.
        # Compare names, including count, before accepting a result.
        if [ -f "$corpus/env.txt" ]; then
            if ! diff -u <(awk 'NF && $1 !~ /^#/ {print $1}' "$corpus/env.txt" | sort) <(awk '{print $1}' "$out/dispatch-run" | sort); then
                echo "Dispatch runner result set differs from fixture manifest" >&2; return 1
            fi
        fi
        sort "$out/dispatch-run" >"$out/dispatch.txt"
    fi
    if [ "${GPU_LOCKED:-0}" != 1 ]; then exec 9>/data/games/gpu.lock; flock 9; fi
    "${run[@]}" --translation-corpus "$out/corpus.txt" >"$out/corpus.log" 2>&1
    grep -qE '^[cg] ' "$out/corpus.txt"
    "${run[@]}" --conformance >"$out/conformance.log" 2>&1
    # (Result lines only, without times.)
    grep -E '^(PASS |FAIL |conformance: [0-9]+ of [0-9]+ cases pass)' "$out/conformance.log" | sort >"$out/conformance.txt"
    grep -q '^PASS ' "$out/conformance.txt"
    if [ -n "$corpus" ]; then echo 'dispatch checked' >"$out/tierA.complete"; else echo 'dispatch pending' >"$out/tierA.complete"; fi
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
# The front end's diagnostics block (its last one), per flip at the heartbeat before it.
lines = log.splitlines()
pats = {
    "held_runs": r"held runs \(`tune held_runs`\): (\d+) runs planned in stretches \((\d+) worker chunks",
    "past_runs": r"recording past runs: (\d+) runs gone past, (\d+) committed, (\d+) dropped",
    "past_waits": r"recording past label waits: (\d+) stretches, (\d+) committed, (\d+) dropped",
    "par_runs": r"parallel runs: (\d+) runs .*?(\d+) chunks to workers .*?(\d+) stopped early",
    "stale_stretches": r"stale pages uploaded before their stretch .*?: (\d+) stretches",
    "eop_labels": r"end-of-pipe writes without a full barrier: (\d+) labels",
}
names = {"held_runs": ["held_runs", "held_chunks"], "past_runs": ["past_runs", "past_committed", "past_dropped"],
         "past_waits": ["past_wait_stretches", "past_wait_committed", "past_wait_dropped"],
         "par_runs": ["par_runs", "par_chunks", "par_stopped"], "stale_stretches": ["stale_stretches"], "eop_labels": ["eop_labels"]}
for key, pat in pats.items():
    hit = None
    for i, l in enumerate(lines):
        m = re.search(pat, l)
        if m: hit = (i, m)
    if not hit:
        # The CP summary omits the stale-repair line when its counter is zero.
        # Require the other CP summary lines so missing diagnostics remain missing.
        if key == "stale_stretches" and "par_runs_per_kflip" in out and re.search(pats["eop_labels"], log):
            out["stale_stretches_per_kflip"] = 0
        continue
    i, m = hit
    f = flips
    for l in reversed(lines[:i]):
        if "Linux heartbeat:" in l:
            f = max(float(re.search(r"flips=(\d+)", l).group(1)), 1); break
    for n, v in zip(names[key], m.groups()):
        out[n + "_per_kflip"] = 1000 * float(v) / f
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
if len(sys.argv) < 4:
    sys.exit("at least three baseline samples are required")
for f in sys.argv[1:]:
    seen = set()
    for line in open(f):
        k, v = line.split()
        if k in seen:
            sys.exit(f"duplicate counter {k} in {f}")
        seen.add(k)
        vals.setdefault(k, []).append(float(v))
if not vals or any(len(v) != len(sys.argv) - 1 for v in vals.values()):
    sys.exit("baseline samples have missing counters")
for k in sorted(vals):
    v = vals[k]
    print(f"{k} {min(v):.6g} {max(v):.6g} {len(v)}")
PY
}

replay() {
    python3 "$(dirname -- "${BASH_SOURCE[0]}")/golden-replay.py" "$@"
}

compare() {
    local g=${1:?golden dir} n=${2:?new dir} bad=0 checked=0
    if [ -s "$g/errors.txt" ] || [ -s "$n/errors.txt" ]; then echo "Tier A recorded errors"; bad=1; fi
    if [ -e "$g/corpus.txt" ] || [ -e "$g/conformance.txt" ] || [ -e "$g/tierA.complete" ]; then
        local files=(tierA.complete corpus.txt conformance.txt tests.txt)
        if [ -e "$g/dispatch.txt" ] || [ -e "$n/dispatch.txt" ]; then files+=(dispatch.txt); fi
        for f in "${files[@]}"; do
            checked=1
            if [ ! -s "$g/$f" ] || [ ! -s "$n/$f" ]; then echo "MISSING OR EMPTY $f"; bad=1; continue; fi
            if ! cmp -s "$g/$f" "$n/$f"; then
                echo "DIFF $f"; diff "$g/$f" "$n/$f" | head -20 || true; bad=1
            else
                echo "same $f ($(wc -l <"$g/$f") lines)"
            fi
        done
    fi
    if [ -e "$g/replay-digest.txt" ] || [ -e "$n/replay-digest.txt" ]; then
        checked=1
        # The gate is an interleaved old/new check within the candidate's captured replay,
        # not equality between independently captured sessions.
        replay --require-ab "$n/replay-digest.txt" || bad=1
    fi
    for b in "$g"/band-*.txt; do
        [ -f "$b" ] || continue
        local t=${b##*/band-}; t=${t%.txt}
        local samples=0
        for c in "$n"/counters-"$t"*.txt; do
            [ -f "$c" ] || continue
            samples=$((samples + 1))
            checked=1
            python3 - "$b" "$c" "${GOLDEN_WIDEN:-0.10}" "$(dirname -- "${BASH_SOURCE[0]}")" <<'PY' || bad=1
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[4])
from golden_hitches import translation_exceptions
band = {l.split()[0]: tuple(map(float, l.split()[1:3])) for l in open(sys.argv[1])}
w = float(sys.argv[3]); out = 0
sample = {k: float(v) for k, v in (line.split() for line in open(sys.argv[2]))}
if not band or set(band) - set(sample):
    sys.exit(f"empty band or missing counters: {sorted(set(band) - set(sample))}")
for k, v in sample.items():
    if k not in band: continue
    lo, hi = band[k]; pad = max(w * max(abs(lo), abs(hi)), 2.0 if k.endswith('_per_kflip') else 0.0)
    if k in ('recovered_faults', 'kernel_io_retries'): continue  # (informational)
    # Fewer waits or stalls are an improvement; only their upper bound is a gate.
    upper_only = k in (
        "past_wait_stretches_per_kflip", "past_wait_committed_per_kflip",
        "past_wait_dropped_per_kflip", "stale_stretches_per_kflip",
        "scene_stalls_per_kflip", "gameplay_stalls_per_kflip",
    )
    ok = v <= hi + pad if upper_only else lo - pad <= v <= hi + pad
    bound = f"upper {hi:.6g}" if upper_only else f"band [{lo:.6g}, {hi:.6g}]"
    proofs = translation_exceptions(sys.argv[2], k, sample, hi + pad) if not ok and v > hi + pad else []
    if proofs:
        ok = True
        print(f"translation exception {k}: {'; '.join(proofs)}")
    print(f"{'  in' if ok else 'OUT '} {sys.argv[2].rsplit('/',1)[-1]} {k} {v:.6g} {bound}")
    out |= not ok
sys.exit(out)
PY
        done
        if [ "$samples" = 0 ]; then echo "MISSING counters for $t"; bad=1; fi
    done
    if [ "$checked" = 0 ]; then echo "No golden checks found"; bad=1; fi
    [ $bad = 0 ] && echo "golden: PASS" || { echo "golden: FAIL"; exit 1; }
}

case $cmd in
    tierA) tierA "$@" ;;
    collect) collect "$@" ;;
    band) band "$@" ;;
    compare) compare "$@" ;;
    replay) replay "$@" ;;
    *) echo "unknown subcommand $cmd" >&2; exit 2 ;;
esac
