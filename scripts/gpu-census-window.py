#!/usr/bin/env python3
"""Bind explicitly to one owned control file and collect a bounded profiling window.

Never launches a game, chooses a PID, presses buttons, or quits a process.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time


def check_binding(argv, actual_home, expected_home, control, owner):
    if actual_home != str(expected_home):
        raise ValueError('test home mismatch')
    if argv.count('--control') != 1 or argv.index('--control') + 1 >= len(argv):
        raise ValueError('process has no unique control argument')
    if Path(argv[argv.index('--control') + 1]) != control:
        raise ValueError('process does not own this control file')
    if control.parent != owner or control.suffix != '.ctl':
        raise ValueError('control file is outside this run directory')


def start_ticks(process):
    return (process / 'stat').read_text().rsplit(')', 1)[-1].split()[19]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid', type=int, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--owner-dir', type=Path, required=True)
    parser.add_argument('--expected-home', type=Path, required=True)
    parser.add_argument('--elf-sha256', required=True)
    parser.add_argument('--device', type=Path, required=True)
    parser.add_argument('--name', choices=['still', 'drive'], required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    process = Path('/proc') / str(args.pid)
    control = args.control.absolute()
    owner = args.owner_dir.absolute()
    if control.is_symlink() or not control.is_file() or owner.is_symlink():
        parser.error('control must be an existing regular file in the owned run directory')
    if process.stat().st_uid != os.getuid():
        parser.error('process belongs to another user')
    argv = (process / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    # Only retain the home field; do not log or export the rest of the environment.
    home = next((entry.partition(b'=')[2].decode() for entry in (process / 'environ').read_bytes().split(b'\0')
                 if entry.startswith(b'DSPORT_HOME=')), None)
    check_binding(argv, home, args.expected_home, control, owner)
    if hashlib.sha256((process / 'exe').read_bytes()).hexdigest() != args.elf_sha256:
        parser.error('ELF hash mismatch')
    if (args.device / 'vendor').read_text().strip() != '0x1002':
        parser.error('selected GPU is not AMD')
    identity = start_ticks(process)
    print(json.dumps(dict(pid=args.pid, control=str(control), home=home,
                          elf_sha256=args.elf_sha256, name=args.name, check_only=args.check_only)), flush=True)
    if args.check_only:
        return
    spec = importlib.util.spec_from_file_location('telemetry', Path(__file__).with_name('gpu-census-telemetry.py'))
    telemetry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(telemetry)
    def command(line):
        if start_ticks(process) != identity:
            raise ValueError('process identity changed')
        # No creation and no symlink following; never attach after the runner removed its file.
        fd = os.open(control, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
        try:
            os.write(fd, (line + '\n').encode())
        finally:
            os.close(fd)
    with (owner / f'census-{args.name}-telemetry.jsonl').open('x') as out:
        out.write(json.dumps(dict(clock_ticks_per_second=os.sysconf('SC_CLK_TCK'),
                                  device=str(args.device.resolve()), units='bytes, microwatts, Hz, millidegrees C, cumulative CPU ticks')) + '\n')
        for line in [f'note census-{args.name}-begin', f'shot census-{args.name}-begin', 'status',
                     'profile reset', 'engine reset', 'frametimes', 'cpusample gpu- 10 clock', 'timeline 120']:
            command(line)
        until = time.monotonic() + 20
        while time.monotonic() < until:
            if start_ticks(process) != identity:
                raise ValueError('process identity changed')
            out.write(json.dumps(telemetry.sample(args.device, process)) + '\n')
            out.flush()
            time.sleep(min(1, max(0, until - time.monotonic())))
        for line in ['profile report', 'engine report', 'frametimes', 'waits', 'status',
                     f'shot census-{args.name}-end', f'note census-{args.name}-end']:
            command(line)


if __name__ == '__main__':
    main()
