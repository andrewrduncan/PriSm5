#!/usr/bin/env python3
"""Compare Linux diagnostic captures without reading or modifying a shader cache.

Use DS_TRANSLATE_STATS=2 only on untimed runs. After checking the picture,
save a reference using a shot inside that run and the inspected flip range.

  python3 tools/shader-evidence.py old --build abcdef12 --checked race.jpg 120 160 > good.json
  python3 tools/shader-evidence.py new --build 1234abcd --against good.json

Entries include speculative preparation. A match means the same output was
observed in a checked run. It never certifies a draw or the new build's picture.
Retain the reference JSON and named shot together. An absent key is unknown.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

ENTRY = re.compile(r"shader evidence v1 ([0-9a-f]{16}) ([0-9a-f]{16}-[0-9a-f]{16}[-a-z0-9]*\.tr) ([0-9a-f]{64})$")


def capture(run, build):
    entries = {}
    titles, generations = set(), set()
    with (run / "prism5.log").open(errors="replace") as log:
        for line in log:
            if "Linux native bootstrap; game " in line:
                titles.add(line.split("bootstrap; game ", 1)[1].split(";", 1)[0].strip())
            if "shader evidence " not in line:
                continue
            match = ENTRY.search(line.rstrip())
            if not match:
                raise ValueError("missing or malformed shader evidence")
            generation, key, digest = match.groups()
            generations.add(generation)
            if entries.setdefault(key, digest) != digest:
                raise ValueError(f"conflicting outputs for {key}")
    identity = json.loads((run / "pipeline-reuse.json").read_text())["identity"]
    if len(titles) != 1 or len(generations) != 1 or not entries:
        raise ValueError("expected one title and translator with recorded outputs")
    if not isinstance(identity, list) or len(identity) != 2 or not all(identity):
        raise ValueError("missing device or driver identity")
    return dict(schema=1, run=str(run.resolve()), title=titles.pop(), build=build,
                translator=generations.pop(), identity=identity, entries=entries)


def compare(old, new):
    if old["schema"] != new["schema"] or old["title"] != new["title"] or not old.get("checked"):
        raise ValueError("need a checked reference for the same game and version")
    a, b = old["entries"], new["entries"]
    changed = sorted(k for k in a.keys() & b.keys() if a[k] != b[k])
    return dict(reference={k: v for k, v in old.items() if k != "entries"},
                candidate={k: v for k, v in new.items() if k != "entries"},
                same_driver=old["identity"] == new["identity"],
                equal=len(a.keys() & b.keys()) - len(changed),
                changed=changed, missing=sorted(a.keys() - b.keys()),
                added=sorted(b.keys() - a.keys()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--build", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checked", nargs=3, metavar=("SHOT", "FIRST", "LAST"))
    mode.add_argument("--against", type=Path)
    args = parser.parse_args()
    try:
        result = capture(args.run, args.build)
        if args.checked:
            name, first, last = args.checked
            shot = (args.run / name).resolve()
            relative = shot.relative_to(args.run.resolve())
            if not 0 <= int(first) <= int(last) or not shot.stat().st_size:
                raise ValueError("expected a nonempty shot and ordered flip range")
            result["checked"] = dict(shot=str(relative), first=int(first), last=int(last),
                                     sha256=hashlib.sha256(shot.read_bytes()).hexdigest())
        else:
            result = compare(json.loads(args.against.read_text()), result)
        print(json.dumps(result, indent=2, sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
