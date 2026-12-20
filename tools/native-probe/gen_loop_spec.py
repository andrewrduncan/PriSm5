#!/usr/bin/env python3
"""Synthetic loop-carried VMEM hazard E2 fixture.

Usage: gen_loop_spec.py <guest.bin> <host.bin> <output.json>
Assemble shaders/loop-carried-load.s (guest gfx1013 llvm-mc, host aco_lift).
"""
import json
import pathlib
import sys


def main():
    guest, host, output = map(pathlib.Path, sys.argv[1:])
    base = 0x1100000000
    code = base + 0x20000
    def sharp(va):
        return [va & 0xFFFFFFFF, va >> 32, 0x10000, 0x30005004]
    spec = {
        "code_va": code,
        "guest_code": guest.read_bytes().hex(),
        "host_code": host.read_bytes().hex(),
        "rsrc1": 0x402C0000,
        "rsrc2": 0x10,
        "host_vgprs": 3,
        "user": sharp(base) + sharp(base + 0x10000),
        "groups": [1, 1, 1],
        "threads": [1, 1, 1],
        "initiator": 0x41,
        "regions": [
            {"va": base, "size": 0x10000, "kind": "data"},
            {"va": base + 0x10000, "size": 0x10000, "kind": "data"},
            {"va": code, "size": 0x10000, "kind": "code"},
        ],
        "patches": [],
    }
    output.write_text(json.dumps(spec) + "\n")


if __name__ == "__main__":
    main()
