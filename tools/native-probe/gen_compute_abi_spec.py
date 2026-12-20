#!/usr/bin/env python3
"""Synthetic 3D workgroup/local-ID and TG_SIZE E2 test, with two waves per group.

Usage: gen_compute_abi_spec.py <guest.bin> <host.bin> <output.json>
Assemble shaders/compute-abi.s with llvm-mc gfx1013 and aco_lift
--compute-rsrc2=0x1788 for the host gfx target.
"""
import json
import pathlib
import sys


def main():
    guest, host, output = map(pathlib.Path, sys.argv[1:])
    base = 0x1100000000
    code = base + 0x20000
    spec = {
        "code_va": code,
        "guest_code": guest.read_bytes().hex(),
        "host_code": host.read_bytes().hex(),
        "rsrc1": 0x402C0001,
        "rsrc2": 0x1788,
        "host_vgprs": 5,
        "user": [base & 0xFFFFFFFF, (base >> 32) | (4 << 16), 1536, 0x5204],
        "groups": [2, 3, 2],
        "threads": [4, 5, 4],
        "initiator": 0x41,
        "regions": [
            {"va": base, "size": 0x10000, "kind": "data"},
            {"va": code, "size": 0x10000, "kind": "code"},
        ],
        "patches": [],
    }
    output.write_text(json.dumps(spec) + "\n")


if __name__ == "__main__":
    main()
