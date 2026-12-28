#!/usr/bin/env python3
"""Arm exactly one frame capture after a nearly white interval screenshot.

This detects a capture opportunity, not a rendering fault. The capture is of
the next recorded frame; inspect it before calling it the white frame itself.
Never launches, steers, pauses or quits a game. Requires an explicit owned PID.
"""
import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import re
import time


def white_fraction(pixels, width=16, height=9, threshold=245):
    if len(pixels) != width * height or width < 1 or height < 3:
        raise ValueError("wrong RGB grid dimensions")
    # Exclude letterbox bars. A colourful bright scene is not a white screen.
    middle = pixels[width:width * (height - 1)]
    return sum(min(p[:3]) >= threshold for p in middle) / len(middle)


def check_binding(argv, actual_home, expected_home, control, owner):
    if actual_home != str(expected_home):
        raise ValueError("test home mismatch")
    if argv.count("--control") != 1:
        raise ValueError("no unique control argument")
    if Path(argv[argv.index("--control") + 1]) != control:
        raise ValueError("PID does not own control")
    if control.parent != owner or control.suffix != ".ctl":
        raise ValueError("control outside owned run directory")


def ticks(process):
    return (process / "stat").read_text().rsplit(")", 1)[-1].split()[19]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pid", type=int, required=True)
    p.add_argument("--control", type=Path, required=True)
    p.add_argument("--owner-dir", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--expected-home", type=Path, required=True)
    p.add_argument("--elf-sha256", required=True)
    p.add_argument("--minimum-second", type=int, default=90)
    p.add_argument("--coverage", type=float, default=0.98)
    p.add_argument("--timeout", type=float, default=600)
    a = p.parse_args()
    if not 0.9 <= a.coverage <= 1 or not 1 <= a.timeout <= 900:
        p.error("coverage must be0.9..1 and timeout1..900")
    process = Path("/proc") / str(a.pid)
    control, owner = a.control.absolute(), a.owner_dir.absolute()
    if control.is_symlink() or not control.is_file() or process.stat().st_uid != os.getuid():
        p.error("control must be a regular owned file; PID must belong to this user")
    if a.run_dir.parent != a.expected_home / "linux-runs" or not a.run_dir.name.endswith(f"-{a.pid}"):
        p.error("run directory does not match test home and PID")
    argv = (process / "cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    home = next((e.partition(b"=")[2].decode() for e in (process / "environ").read_bytes().split(b"\0") if e.startswith(b"DSPORT_HOME=")), None)
    check_binding(argv, home, a.expected_home, control, owner)
    if hashlib.sha256((process / "exe").read_bytes()).hexdigest() != a.elf_sha256:
        p.error("ELF hash mismatch")
    identity = ticks(process)
    from PIL import Image
    seen, previous = set(), deque(maxlen=4)
    until = time.monotonic() + a.timeout
    with (a.run_dir / "white-capture-grid.jsonl").open("x") as out:
        print("bound", a.pid, str(control), flush=True)
        while time.monotonic() < until:
            if ticks(process) != identity:
                raise ValueError("process identity changed")
            for f in sorted(a.run_dir.glob("elapsed-????s.png")):
                m = re.fullmatch(r"elapsed-(\d{4})s\.png", f.name)
                if not m or f.name in seen or int(m[1]) < a.minimum_second:
                    continue
                try:
                    with Image.open(f) as im:
                        im = im.convert("RGB").resize((16, 9), Image.Resampling.BOX)
                        fraction = white_fraction(list(im.getdata()))
                except (OSError, ValueError):
                    continue  # The screenshot writer may still have this file open.
                seen.add(f.name)
                row = dict(file=f.name, white_fraction=fraction)
                out.write(json.dumps(row) + "\n")
                out.flush()
                if fraction < a.coverage:
                    previous.append(f.name)
                    continue
                if ticks(process) != identity:
                    raise ValueError("process identity changed before capture")
                result = dict(pid=a.pid, control=str(control), screenshot=f.name,
                              preceding=list(previous), white_fraction=fraction,
                              note="One capture armed AFTER detection; validate the recorded frame by eye.")
                # Exclusive file plus one append: restarting this helper cannot capture twice.
                with (a.run_dir / "white-capture-trigger.json").open("x") as report:
                    json.dump(result, report, indent=2)
                fd = os.open(control, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
                try:
                    os.write(fd, (f"note white-trigger-from-{f.stem}\ncapture\nprofile report\nshot white-trigger\n").encode())
                finally:
                    os.close(fd)
                print(json.dumps(result), flush=True)
                return
            time.sleep(0.1)
    print("no white screenshot detected; no capture armed", flush=True)


if __name__ == "__main__":
    main()
