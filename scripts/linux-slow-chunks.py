#!/usr/bin/env python3
"""Resolve slow chunk samples offline using the same executable and shared objects as the play."""
import argparse
from collections import defaultdict
from pathlib import Path
import re
import subprocess
import sys

FRAME = re.compile(r"0x[0-9a-f]+\((.*?) base=0x[0-9a-f]+ elf=(0x[0-9a-f]+)\)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--binary", type=Path, help="path to the play's prism5 if it moved")
    args = parser.parse_args()
    with args.log.open(errors="replace") as log:
        samples = [line.rstrip() for line in log if "slow chunk stack: " in line]
    if not samples:
        sys.exit("No slow chunk stack samples in log")

    addresses = defaultdict(set)
    for sample in samples:
        for module, offset in FRAME.findall(sample):
            addresses[module].add(offset)

    symbols = {}
    for module, offsets in addresses.items():
        path = args.binary if args.binary and Path(module).name == "prism5" else Path(module)
        if not path.is_file():
            print(f"Missing module: {path}", file=sys.stderr)
            continue
        # One invocation per module. -a delimits the variable number of inline callers.
        output = subprocess.run(
            ["addr2line", "-a", "-f", "-C", "-i", "-e", str(path)],
            input="\n".join(sorted(offsets)) + "\n", text=True, stdout=subprocess.PIPE, check=True,
        ).stdout
        entries = re.split(r"(?m)^0x([0-9a-fA-F]+)\n", output)
        for offset, body in zip(entries[1::2], entries[2::2]):
            lines = body.splitlines()
            symbols[module, hex(int(offset, 16))] = " <- ".join(
                f"{name} ({source})" for name, source in zip(lines[::2], lines[1::2])
            )

    for sample in samples:
        header, frames = sample.split(" ip=", 1)
        ip, frames = frames.split(" fp_returns=[", 1)
        returns, raw = frames.removesuffix("]").split("] raw_candidates=[", 1)
        print(header)
        for label, field in [("ip", ip), ("frame-pointer returns", returns), ("raw candidates", raw)]:
            print(f"  {label}")
            if not field:
                print("    (empty)")
                continue
            for word in field.split(", "):
                match = FRAME.fullmatch(word)
                if match:
                    module, offset = match.groups()
                    print(f"    {Path(module).name}+{offset}  {symbols.get((module, offset), 'unresolved')}")
                else:
                    print(f"    {word}  unresolved")


if __name__ == "__main__":
    main()
