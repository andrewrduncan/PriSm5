#!/usr/bin/env python3
"""Summarize a saved barrier-segment timeline; never starts or controls a process."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re


def union_us(spans):
    end = None
    total = 0.0
    for start, stop in sorted(spans):
        total += max(0.0, stop - max(start, end if end is not None else start))
        end = max(stop, end if end is not None else stop)
    return total


def summarize(data):
    events = data['traceEvents']
    tracks = {e['tid']: e.get('args', {}).get('name', '') for e in events if e.get('ph') == 'M'}
    flips = [e for e in events if tracks.get(e.get('tid')) == 'flips']
    # Trace boundaries are command-processor flips, not presented-frame intervals.
    frames = max(0, len(flips) - 1)
    passes = defaultdict(lambda: [0.0, 0])
    cpu = defaultdict(lambda: [0.0, 0])
    busy = []
    for e in events:
        if e.get('ph') != 'X':
            continue
        track = tracks.get(e.get('tid'), '')
        duration = float(e.get('dur', 0))
        if duration < 0:
            raise ValueError('negative trace duration')
        if track == 'GPU segments':
            # Keep the entire mixed-program group; do not invent per-shader timing.
            name = re.sub(r' \(\d+ commands\)$', '', e['name'])
            passes[name][0] += duration
            passes[name][1] += 1
            busy.append((float(e['ts']), float(e['ts']) + duration))
        elif track.startswith('gpu-') and not track.endswith((' queued', ' subs')):
            # Separate tracks and names: nested scopes may overlap and are not additive.
            key = track + ': ' + e['name']
            cpu[key][0] += duration
            cpu[key][1] += 1
    if not passes:
        raise ValueError('no GPU segments: cannot rank shaders from batch command counts')
    def rows(table):
        return [dict(group=k, total_ms=v[0] / 1000, samples=v[1],
                     ms_per_cp_flip=v[0] / 1000 / frames if frames else None)
                for k, v in sorted(table.items(), key=lambda item: (-item[1][0], item[0]))[:20]]
    return dict(cp_flip_intervals=frames, gpu_segment_union_ms=union_us(busy) / 1000,
                top20_pass_groups=rows(passes), top20_cpu_scopes=rows(cpu),
                caveat='Measured segment groups, including mixed shaders; CPU scopes may overlap. '
                       'CP flips are not presentation samples. No per-shader time inferred.')


def segment_shaders(text):
    """Extract the aggregate segment table, not batch-most-frequent labels or ring top12."""
    start = text.find('gpu time by barrier segment (DS_PROFILE_GPU_STAMPS=seg):')
    if start < 0:
        raise ValueError('no segment profile table')
    rows = []
    for line in text[start:].splitlines()[1:]:
        match = re.fullmatch(r'\s+(cs|draws) (0x[0-9a-f]+): (\d+) ms, (\d+) commands, ([\d.]+) us each(?:; code ([0-9a-f]+))?', line)
        if not match:
            break
        kind, address, ms, count, us, code = match.groups()
        rows.append(dict(kind=kind, address=address, attributed_ms=int(ms), commands=int(count),
                         mean_attributed_us=float(us), code_hash=code))
    if not rows:
        raise ValueError('empty segment shader table')
    return sorted(rows, key=lambda r: (-r['attributed_ms'], r['address']))[:20]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('timeline', type=Path)
    parser.add_argument('--profile', type=Path, help='one window profile report, not a concatenated log')
    args = parser.parse_args()
    result = summarize(json.loads(args.timeline.read_text()))
    if args.profile:
        result['top20_shader_segment_attributions'] = segment_shaders(args.profile.read_text())
        result['shader_caveat'] = 'Segment duration split equally per command; integer ms rounded down; not exact shader timing.'
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
