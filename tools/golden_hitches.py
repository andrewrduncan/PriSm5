"""Conservative evidence for a Tier B max-frame translation exception.

A counter file may have a sibling <stem>.prism5.log, the unedited log from
that same run. The four standard frame reports delimit the scene and gameplay
windows. A missing or inconsistent log cannot excuse a regression.
"""

import re
from pathlib import Path

REPORT = re.compile(
    r"frame times at flip (\d+): (\d+) intervals, ([\d.]+) flips/s; "
    r"ms mean ([\d.]+), p50 ([\d.]+), p90 ([\d.]+), p99 ([\d.]+), max ([\d.]+)"
    r";.*?; worst ([^;]+);"
)
WORST = re.compile(r"(\d+) ms \(flip (\d+)\)")
HITCH = re.compile(r"^\[\s*([\d.]+)\]\[vblank\].*hitch: flip (\d+) took (\d+) ms .*?; longest: (.*)$")
TRANSLATION = re.compile(r"translation (\d+) ms on ([^ ]+) \(([^()]+) (0x[0-9a-fA-F]+)\)")
COMPILED = re.compile(r"^\[\s*([\d.]+)\]\[([^]]+)\].*?([A-Za-z]+) shader (0x[0-9a-fA-F]+): translated in (\d+) ms")


def translation_exceptions(counter_file, counter, sample, upper):
    """Return audited flip/reason strings, or [] if any excess is unproved."""
    if counter not in ("scene_frame_max_ms", "gameplay_frame_max_ms"):
        return []
    log = Path(counter_file).with_suffix(".prism5.log")
    if not log.is_file():
        return []
    lines = log.read_text(errors="replace").splitlines()
    reports = [m for line in lines if (m := REPORT.search(line))]
    if len(reports) != 4:
        return []
    index = 1 if counter.startswith("scene_") else 3
    phase = counter.removesuffix("frame_max_ms")
    report = reports[index]
    # Join the exact counter window to the report, not just a similar hitch.
    fields = ("flips_per_s", "frame_mean_ms", "frame_p50_ms", "frame_p90_ms", "frame_p99_ms", "frame_max_ms")
    for field, value in zip(fields, report.groups()[2:8], strict=True):
        if sample.get(phase + field) != float(value):
            return []
    end, count = int(report[1]), int(report[2])
    if end - int(reports[index - 1][1]) != count:
        return []
    worst = [(int(ms), int(flip)) for ms, flip in WORST.findall(report[9])]
    if not worst or abs(worst[0][0] - sample[counter]) > 0.5:
        return []
    if any(not end - count < flip <= end for _, flip in worst):
        return []
    # The report lists its largest intervals. A listed in-band interval must
    # remain, or we cannot bound the largest unlisted interval.
    if any(a[0] < b[0] for a, b in zip(worst, worst[1:])) or worst[-1][0] + 0.5 > upper:
        return []
    hitches = [m for line in lines if (m := HITCH.match(line))]
    compiled = [m for line in lines if (m := COMPILED.match(line))]
    proofs = []
    for duration, flip in worst:
        if duration + 0.5 <= upper:
            break
        matches = [m for m in hitches if int(m[2]) == flip and int(m[3]) == duration]
        if len(matches) != 1:
            return []
        hitch = matches[0]
        end_ms = float(hitch[1])
        candidates = []
        for trans in TRANSLATION.finditer(hitch[4]):
            translation_ms, thread, stage, address = trans.groups()
            translation_ms = int(translation_ms)
            # The attributed translation alone must account for the excess.
            if duration + 0.5 - translation_ms > upper:
                continue
            for shader in compiled:
                time, compiled_thread, compiled_stage, compiled_address, elapsed = shader.groups()
                time = float(time)
                if (compiled_thread == thread and compiled_stage == stage
                        and compiled_address.lower() == address.lower() and int(elapsed) == translation_ms
                        and end_ms - duration - 0.5 <= time - translation_ms
                        and time <= end_ms + 0.5):
                    candidates.append((translation_ms, stage, address))
        if len(candidates) != 1:
            return []
        ms, stage, address = candidates[0]
        proofs.append(f"flip {flip}: {duration} ms, {stage} {address} translated in {ms} ms")
    return proofs
