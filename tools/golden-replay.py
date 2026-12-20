#!/usr/bin/env python3
"""Compare one captured replay session per file, including self-repeatability."""
import pathlib
import re
import sys

INPUT = re.compile(r"replay input digest v1: ([0-9a-f]+); (.*); coverage (.*)$")
GUEST = re.compile(r"guest replay digest v1 iteration (\d+) (\S+): packet ([0-9a-f]+) \((\d+)\), work ([0-9a-f]+) \((\d+)\); coverage (.*)$")
HAL = re.compile(r"HAL recording digest v1 iteration (\d+) queue (\S+): ([0-9a-f]+); (\d+) batches, (\d+) commands; .*?coverage (.*)$")
DONE = re.compile(r"replay (\d+)/(\d+): .*?forced (\d+),")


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
            completed.append(tuple(map(int, match.groups())))
    if len(inputs) != 1 or len(completed) < 2:
        raise ValueError(f"{path}: need one replay input and at least two completed iterations")
    total = completed[0][1]
    if completed != [(i, total, 0) for i in range(1, total + 1)]:
        raise ValueError(f"{path}: incomplete replay or forced label waits")
    return inputs[0], levels, set(range(1, total + 1))


def add(levels, key, iteration, value, coverage):
    records = levels.setdefault(key, {})
    if iteration in records:
        raise ValueError(f"duplicate {key} iteration {iteration}")
    records[iteration] = (value, coverage)


def report(label, records, comparable=True):
    values = {value for value, _ in records}
    partial = sorted({coverage for _, coverage in records if not coverage.startswith("complete")})
    if len(values) != 1:
        print(f"DIFF {label}: {len(values)} distinct observations")
    if partial or not comparable:
        observation = "matching observed values; " if len(values) == 1 else ""
        print(f"NOT CHECKED {label}: " + observation + ("; ".join(partial) or "input coverage or identity differs"))
    if len(values) == 1 and not partial and comparable:
        print(f"same {label}")
        return True
    return False


def compare(old, new):
    old_input, old_levels, old_iterations = read_capture(old)
    new_input, new_levels, new_iterations = read_capture(new)
    comparable = report("replay input", [old_input, new_input])
    passed = comparable
    for level in ("packet", "work", "HAL"):
        keys = sorted(key for key in old_levels.keys() | new_levels.keys() if key[0] == level)
        if not keys:
            print(f"NOT CHECKED {level}: no recorded queues")
            passed = False
        for key in keys:
            label = " ".join(key)
            a = old_levels.get(key, {})
            b = new_levels.get(key, {})
            if a.keys() != old_iterations or b.keys() != new_iterations:
                print(f"NOT CHECKED {label}: queue missing one or more iterations")
                passed = False
                continue
            passed &= report(label, [*a.values(), *b.values()], comparable)
    return passed


if __name__ == "__main__":
    try:
        if len(sys.argv) != 3:
            raise ValueError("usage: golden-replay.py <reference replay log> <candidate replay log>")
        ok = compare(*sys.argv[1:])
    except (OSError, ValueError) as error:
        print(f"NOT CHECKED replay: {error}")
        ok = False
    print("tier C: PASS" if ok else "tier C: NOT PASSED")
    sys.exit(0 if ok else 1)
