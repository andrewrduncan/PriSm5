#!/usr/bin/env python3
"""critpath.py TIMELINE.json: where the frame time goes across the command processors and the GPU
(docs/design/async-compute.md, stage 0).

Reads a `timeline <flips>` capture (Chrome trace JSON in the run directory). With `DS_CRITPATH=1`
the command processors' wait spans name where the awaited write was when the wait began. Prints,
per flip interval on average:
  - each CP track's time blocked in label waits, by writer and class;
  - the time the graphics CP and compute queue 0x50 were both blocked (a chain neither breaks);
  - the GPU's busy time (the union of its batch spans) and the time both CPs were blocked while
    the GPU was idle (the latency the GPU's overlap cannot hide: what stage 2 can win);
  - the GPU's idle time while either CP was blocked.
"""
import json, re, sys
from collections import defaultdict


def union(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def intersect(x, y):
    i = j = 0
    out = []
    while i < len(x) and j < len(y):
        a, b = max(x[i][0], y[j][0]), min(x[i][1], y[j][1])
        if a < b:
            out.append([a, b])
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return out


def complement(x, lo, hi):
    out, t = [], lo
    for a, b in x:
        if a > t:
            out.append([t, min(a, hi)])
        t = max(t, b)
    if t < hi:
        out.append([t, hi])
    return out


def total(x):
    return sum(b - a for a, b in x)


def main(path):
    d = json.load(open(path))
    names = {e["tid"]: e["args"]["name"] for e in d["traceEvents"] if e.get("ph") == "M"}
    spans = defaultdict(list)
    flips = []
    for e in d["traceEvents"]:
        if e.get("ph") == "X":
            spans[names.get(e["tid"], "?")].append((e["ts"], e["ts"] + e["dur"], e["name"]))
        elif e.get("ph") == "i":
            flips.append(e["ts"])
    flips.sort()
    if len(flips) < 2:
        sys.exit("fewer than two flips in the capture")
    lo, hi = flips[0], flips[-1]
    n = len(flips) - 1
    per = lambda us: us / n / 1000.0
    clip = lambda iv: [[max(a, lo), min(b, hi)] for a, b, *_ in iv if b > lo and a < hi]
    print(f"{path}: {n} flips, {per(hi - lo):.2f} ms per flip")

    waits = {}
    for track, s in sorted(spans.items()):
        w = [x for x in s if x[2].startswith("wait: label")]
        if not w:
            continue
        by = defaultdict(float)
        for a, b, name in w:
            m = re.search(r"\(written by ([^;)]+)(?:; ([^)]+))?\)", name)
            key = (m.group(1), m.group(2) or "-") if m else ("?", "-")
            for x in clip([(a, b)]):
                by[key] += x[1] - x[0]
        waits[track] = union(clip(w))
        print(f"  {track}: blocked {per(total(waits[track])):.2f} ms per flip")
        for (writer, cls), us in sorted(by.items(), key=lambda kv: -kv[1])[:6]:
            print(f"      <- {writer} [{cls}]: {per(us):.2f} ms")

    gpu_track = next((t for t in spans if t.startswith("GPU (Metal)")), None) or next((t for t in spans if t == "GPU"), None)
    gpu = union(clip(spans[gpu_track])) if gpu_track else []
    gfx, acb = waits.get("gpu-gfx", []), waits.get("gpu-acb0x50", [])
    both = intersect(gfx, acb)
    print(f"  graphics CP and compute 0x50 both blocked: {per(total(both)):.2f} ms per flip")
    if gpu_track:
        idle = complement(gpu, lo, hi)
        # (Command buffers running at once: the summed span time beyond their union.)
        summed = sum(b - a for a, b in clip(spans[gpu_track]))
        print(f"  GPU command buffers overlapping one another: {per(summed - total(gpu)):.2f} ms per flip (summed spans {per(summed):.2f} ms)")
        print(f"  GPU ({gpu_track}) busy {per(total(gpu)):.2f} ms per flip, idle {per(total(idle)):.2f}")
        print(f"  GPU idle while compute 0x50 blocked: {per(total(intersect(idle, acb))):.2f} ms; while the graphics CP blocked: {per(total(intersect(idle, gfx))):.2f} ms; while both: {per(total(intersect(idle, both))):.2f} ms")
    else:
        print("  no GPU track (batch stamps off and no Metal commit feedback)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
