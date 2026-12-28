#!/usr/bin/env python3
"""Bounded one-second screenshot requests for one explicitly owned run.

Stops when the white-frame watcher has armed its single capture. Never captures
GPU commands, launches, steers or quits a game. Existing five-second shots remain.
"""
import argparse
import os
from pathlib import Path
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--pid", type=int, required=True)
p.add_argument("--control", type=Path, required=True)
p.add_argument("--run-dir", type=Path, required=True)
a = p.parse_args()
process = Path("/proc") / str(a.pid)
assert process.stat().st_uid == os.getuid()
argv = (process / "cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
assert argv.count("--control") == 1 and Path(argv[argv.index("--control") + 1]) == a.control
assert a.control.suffix == ".ctl" and not a.control.is_symlink()
assert a.run_dir.name.endswith(f"-{a.pid}")
def start():
    return (process / "stat").read_text().rsplit(")", 1)[-1].split()[19]
identity = start()
until, last = time.monotonic() + 180, -1
while time.monotonic() < until and process.exists() and not (a.run_dir / "white-capture-trigger.json").exists():
    assert start() == identity
    age = float(Path("/proc/uptime").read_text().split()[0]) - int(identity) / os.sysconf("SC_CLK_TCK")
    second = int(age)
    if second != last and second % 5 != 0:
        fd = os.open(a.control, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
        try:
            os.write(fd, f"shot elapsed-{second:04d}s\n".encode())
        finally:
            os.close(fd)
        last = second
    time.sleep(.1)
