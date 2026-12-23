#!/usr/bin/env python3
"""Why the card stood idle, from a timeline (`timeline-<flip>.json`).

Each gap between two GPU batches is put to the batch before it: what ended that batch, whether the
next one had been handed over by then, and whether the CPU ran the batch's effects (interrupts, CP
writes) inside the gap. A gap that ends some 35 us after those effects, its next batch long
submitted, is the card waiting for the CPU.

    python3 tools/gpu-gaps.py <timeline.json>
"""
import collections
import json
import re
import sys


def spans(path):
    """The timeline's spans by track: (start us, end us, name)."""
    d = json.load(open(path))
    events = d if isinstance(d, list) else d["traceEvents"]
    names = {(e.get("pid"), e.get("tid")): e["args"]["name"] for e in events if e.get("ph") == "M" and e.get("name") == "thread_name"}
    out = collections.defaultdict(list)
    for e in events:
        if e.get("ph") == "X":
            out[names.get((e.get("pid"), e.get("tid")), "?")].append((e["ts"], e["ts"] + e["dur"], e["name"]))
    for v in out.values():
        v.sort()
    return out


def batch(name):
    m = re.search(r"#(\d+)", name)
    return int(m[1]) if m else None


def gaps(gpu):
    """(from, to, batch before, batch after) where no batch ran on the card."""
    end, last, out = None, None, []
    for a, b, n in gpu:
        if end is not None and a > end and batch(n) != last:
            out.append((end, a, last, batch(n)))
        if end is None or b > end:
            end, last = b, batch(n)
    return out


def main(path):
    tr = spans(path)
    gpu = tr["GPU"]
    why, submitted, effects = {}, {}, {}
    for v in tr.values():
        for a, b, n in v:
            if m := re.match(r"(?:batch|chunk batch)[^#]*#(\d+), \d+ commands \(([^;)]*)", n):
                why[int(m[1])] = m[2]
    for a, b, n in tr["vk submit"]:
        if m := re.match(r"#(\d+)(?:-#(\d+))?", n):
            for s in range(int(m[1]), int(m[2] or m[1]) + 1):
                submitted[s] = b
    for a, b, n in tr["gpu-complete"]:
        if m := re.search(r"effect\(s\) of \S+ #(\d+)", n):
            effects[int(m[1])] = b
    total = gpu[-1][1] - gpu[0][0]
    kinds = collections.defaultdict(list)
    for p, q, before, after in gaps(gpu):
        late = submitted.get(after, 0) > p
        waited = not late and p <= effects.get(before, -1) <= q
        kinds[why.get(before, "?"), "handed over late" if late else "after the CPU's effects" if waited else "submitted"].append(q - p)
    print(f"{total / 1000:.1f} ms of the card, idle {sum(map(sum, kinds.values())) / 1000:.1f} ms")
    for (reason, how), v in sorted(kinds.items(), key=lambda k: -sum(k[1])):
        v.sort()
        print(f"{sum(v) / total:6.1%} {len(v):6} gaps, median {v[len(v) // 2]:6.1f} us, p90 {v[int(len(v) * 0.9)]:6.1f}: batch before ended by {reason}; next {how}")


if __name__ == "__main__":
    main(sys.argv[1])
