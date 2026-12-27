#!/usr/bin/env python3
"""Read one selected GPU and one known process for a bounded diagnostic window."""
import argparse
import json
import os
from pathlib import Path
import time


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def sample(device, process):
    gpu = {name: read(device / name) for name in (
        'vendor', 'device', 'gpu_busy_percent', 'mem_info_vram_used',
        'mem_info_gtt_used', 'pp_dpm_sclk')}
    for hwmon in sorted((device / 'hwmon').glob('hwmon*')):
        for name in ('power1_average', 'freq1_input', 'temp1_input'):
            gpu[f'{hwmon.name}/{name}'] = read(hwmon / name)
    threads = []
    for task in sorted((process / 'task').glob('*')):
        stat = read(task / 'stat')
        if stat is None:
            continue
        # comm may contain whitespace and parentheses. Fields after its final ')' start at #3.
        fields = stat.rsplit(')', 1)[-1].split()
        if len(fields) >= 13:
            threads.append(dict(tid=int(task.name), comm=read(task / 'comm'),
                                utime_ticks=int(fields[11]), stime_ticks=int(fields[12])))
    return dict(monotonic_ns=time.monotonic_ns(), gpu=gpu, threads=threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', required=True, type=Path, help='one PCI device directory, selected by vendor/device')
    parser.add_argument('--pid', required=True, type=int)
    parser.add_argument('--seconds', type=int, default=20, choices=range(1, 41))
    args = parser.parse_args()
    if read(args.device / 'vendor') != '0x1002':
        parser.error('selected device is not AMD')
    process = Path('/proc') / str(args.pid)
    if read(process / 'comm') != 'prism5':
        parser.error('selected PID is not prism5')
    identity = read(process / 'stat')
    start_ticks = identity.rsplit(')', 1)[-1].split()[19] if identity else None
    print(json.dumps(dict(device=str(args.device.resolve()), pid=args.pid,
                          clock_ticks_per_second=os.sysconf('SC_CLK_TCK'),
                          units='memory bytes; power microwatts; freq Hz; temperature millidegrees C; CPU cumulative ticks')), flush=True)
    until = time.monotonic() + args.seconds
    while time.monotonic() < until:
        identity = read(process / 'stat')
        if not identity or identity.rsplit(')', 1)[-1].split()[19] != start_ticks:
            break
        print(json.dumps(sample(args.device, process)), flush=True)
        time.sleep(min(1, max(0, until - time.monotonic())))


if __name__ == '__main__':
    main()
