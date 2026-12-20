#!/usr/bin/env python3
"""Compare one captured replay session per file, including self-repeatability."""
import pathlib
import re
import sys

INPUT = re.compile(r"replay input digest v1: ([0-9a-f]+); (.*); coverage (.*)$")
GUEST = re.compile(r"guest replay digest v1 iteration (\d+) (\S+): packet ([0-9a-f]+) \((\d+)\), work ([0-9a-f]+) \((\d+)\); coverage (.*)$")
HAL = re.compile(r"HAL recording digest v1 iteration (\d+) queue (\S+): ([0-9a-f]+); (\d+) batches, (\d+) commands; .*?coverage (.*)$")
DONE = re.compile(r"replay (\d+)/(\d+)(?: \(([^)]+)\))?: .*?forced (\d+),")


def read_capture(path):
    inputs = []
    levels = {}
    completed = []
    for line in pathlib.Path(path).read_text(errors="replace").splitlines():
        if match := INPUT.search(line):
            inputs.append((match.group(1, 2), match.group(3)))
        elif match := GUEST.search(line):
            iteration, queue, packet, packets, work, works, coverage = match.groups()
            for level, value in (("packet", (packet, packets)), ("work", (work, works))):
                add(levels, (level, queue), int(iteration), value, coverage)
        elif match := HAL.search(line):
            iteration, queue, digest, batches, commands, coverage = match.groups()
            add(levels, ("HAL", queue), int(iteration), (digest, batches, commands), coverage)
        elif match := DONE.search(line):
            iteration, total, mode, forced = match.groups()
            completed.append((int(iteration), int(total), int(forced), mode))
    if len(inputs) != 1 or len(completed) < 2:
        raise ValueError(f"{path}: need one replay input and at least two completed iterations")
    total = completed[0][1]
    if [item[:3] for item in completed] != [(i, total, 0) for i in range(1, total + 1)]:
        raise ValueError(f"{path}: incomplete replay or forced label waits")
    return inputs[0], levels, set(range(1, total + 1)), [item[3] for item in completed]


def add(levels, key, iteration, value, coverage):
    records = levels.setdefault(key, {})
    if iteration in records:
        raise ValueError(f"duplicate {key} iteration {iteration}")
    records[iteration] = (value, coverage)


def report(label, records, comparable=True, observed_packet=False):
    values = {value for value, _ in records}
    partial = sorted({coverage for _, coverage in records
                      if not coverage.startswith("complete")
                      and not (observed_packet and coverage == "observed packet/work")})
    if len(values) != 1:
        print(f"DIFF {label}: {len(values)} distinct observations")
    if partial or not comparable:
        observation = "matching observed values; " if len(values) == 1 else ""
        print(f"NOT CHECKED {label}: " + observation + ("; ".join(partial) or "input coverage or identity differs"))
    if len(values) == 1 and not partial and comparable:
        print(f"same {label}")
        return True
    return False


def interleaved(modes):
    if len(set(modes)) != 2 or None in modes:
        return False
    names = {mode.partition("=")[0] for mode in modes}
    return len(names) == 1 and all(a != b for a, b in zip(modes, modes[1:]))


def compare(old, new):
    old_input, old_levels, old_iterations, old_modes = read_capture(old)
    new_input, new_levels, new_iterations, _ = read_capture(new)
    same_session = pathlib.Path(old).samefile(new)
    full_input = report("replay input", [old_input, new_input])
    comparable = full_input or same_session
    packet_passed = False
    for level in ("packet", "work", "HAL"):
        keys = sorted(key for key in old_levels.keys() | new_levels.keys() if key[0] == level)
        level_passed = bool(keys)
        if not keys:
            print(f"NOT CHECKED {level}: no recorded queues")
        for key in keys:
            label = " ".join(key)
            a = old_levels.get(key, {})
            b = new_levels.get(key, {})
            if a.keys() != old_iterations or b.keys() != new_iterations:
                print(f"NOT CHECKED {label}: queue missing one or more iterations")
                level_passed = False
                continue
            level_passed &= report(label, [*a.values(), *b.values()], comparable,
                                   observed_packet=level == "packet" and same_session)
        if level == "packet":
            packet_passed = level_passed
            print("packet level: PASS" if level_passed else "packet level: NOT PASSED")
        else:
            print(f"{level} level: diagnostic ({'stable' if level_passed else 'unstable or incomplete'})")
    if packet_passed and same_session and interleaved(old_modes):
        print("packet A/B equality: PASS (" + ", ".join(sorted(set(old_modes))) + ")")
    elif packet_passed:
        print("packet self-repeatability: PASS; interleaved A/B gate NOT CHECKED")
    return packet_passed


if __name__ == "__main__":
    try:
        if len(sys.argv) not in (2, 3):
            raise ValueError("usage: golden-replay.py <replay log> [candidate replay log]")
        old = sys.argv[1]
        ok = compare(old, sys.argv[2] if len(sys.argv) == 3 else old)
    except (OSError, ValueError) as error:
        print(f"NOT CHECKED replay: {error}")
        ok = False
    sys.exit(0 if ok else 1)
