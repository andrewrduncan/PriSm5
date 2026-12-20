#!/usr/bin/env python3
"""Generate synthetic E2 ray tests for a physical zero box and a PRT null box.

Usage: gen_bvh_spec.py <guest.bin> <host.bin> <output-prefix>
Both binaries are assembled from shaders/bvh-prt.s (guest via llvm-mc, host via aco_lift).
"""
import json
import pathlib
import sys


def main():
    guest, host, prefix = map(pathlib.Path, sys.argv[1:])
    code_va = 0x1100040000
    tree_va = 0x1100000000
    output_va = 0x1100020000
    # BVH base in 256-byte units, one 64 KiB range, type 8; no optional host flags.
    bvh = [tree_va >> 8, 0, 0xFFFF, 0x80000000]
    # Raw buffer store: byte range, no stride, OOB_RAW.
    output = [output_va & 0xFFFFFFFF, output_va >> 32, 0x10000, 0x30005004]
    for kind in ("zero", "prt"):
        spec = {
            "code_va": code_va,
            "guest_code": guest.read_bytes().hex(),
            "host_code": host.read_bytes().hex(),
            "rsrc1": 0x402C0003,
            "rsrc2": 8 << 1,
            "host_vgprs": 16,
            "user": bvh + output,
            "groups": [1, 1, 1],
            "threads": [1, 1, 1],
            "initiator": 0x41,
            "regions": [
                {"va": tree_va, "size": 0x10000, "kind": kind},
                {"va": output_va, "size": 0x10000, "kind": "data"},
                {"va": code_va, "size": 0x10000, "kind": "code"},
            ],
            "patches": [],
        }
        pathlib.Path(f"{prefix}-{kind}.json").write_text(json.dumps(spec) + "\n")


if __name__ == "__main__":
    main()
