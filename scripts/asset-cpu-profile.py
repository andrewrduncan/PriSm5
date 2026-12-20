#!/usr/bin/env python3
"""Sample an already-running Linux game for asset streaming diagnostics."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess


@dataclass(frozen=True)
class Module:
    file: str
    base: int
    size: int


@dataclass(frozen=True)
class Sample:
    comm: str
    tid: int
    period: int
    ip: int
    symbol: str
    dso: str


MODULE = re.compile(r"\bloaded .*? \(([^)]+)\) at (0x[0-9a-f]+) size (0x[0-9a-f]+) entry ", re.I)
SAMPLE = re.compile(r"^\s*(.*?)\s+(\d+)\s*/\s*(\d+)\s+\d+\.\d+:\s+(\d+)\s+cpu-clock(?::u)?:\s+(?:0x)?([0-9a-f]+)\s*(.*?)\s*$", re.I)
CODEC = re.compile(r"decompress|oodle|kraken|zstd|lz4|inflate|huffman|bitreader|bit_reader|fse_decode", re.I)


def modules_from_log(text):
    modules = {}
    for match in MODULE.finditer(text):
        name, base, size = match.groups()
        module = Module(Path(name).name, int(base, 16), int(size, 16))
        if module.size:
            modules[module.base] = module
    return sorted(modules.values(), key=lambda module: module.base)


def samples_from_perf(lines):
    for line in lines:
        match = SAMPLE.match(line)
        if not match:
            continue
        comm, _, tid, period, ip, tail = match.groups()
        symbol, sep, dso = tail.rpartition(" (")
        if not sep:
            symbol, dso = tail, ""
        yield Sample(comm, int(tid), int(period), int(ip, 16), symbol.strip(), dso.removesuffix(")"))


class ModuleIndex:
    def __init__(self, modules):
        self.modules = modules
        self.bases = [m.base for m in modules]

    def find(self, address):
        index = bisect_right(self.bases, address) - 1
        if index < 0:
            return None
        module = self.modules[index]
        return module if address < module.base + module.size else None


def module_files(directory, modules):
    if directory is None:
        return {}
    wanted = {m.file.casefold() for m in modules}
    found = defaultdict(list)
    for root, _, files in os.walk(directory):
        for name in files:
            if name.casefold() in wanted:
                found[name.casefold()].append(Path(root) / name)
    return {name: paths[0] for name, paths in found.items() if len(paths) == 1}


def symbols_for(file):
    if not file or not shutil.which("readelf"):
        return []
    try:
        result = subprocess.run(["readelf", "-Ws", str(file)], capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        return []
    if result.returncode:
        return []
    symbols = []
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[3] == "FUNC" and fields[6] != "UND":
            try:
                start, size = int(fields[1], 16), int(fields[2])
            except ValueError:
                continue
            if size:
                symbols.append((start, start + size, fields[7]))
    return sorted(set(symbols))


def symbol_at(symbols, starts, offset):
    i = bisect_right(starts, offset) - 1
    if i >= 0 and offset < symbols[i][1]:
        return symbols[i]
    return None


def loop_hints(disassembly):
    instructions = []
    for line in disassembly.splitlines():
        match = re.match(r"^\s*([0-9a-f]+):\s+([a-z][\w.]*)\s*(.*)$", line, re.I)
        if match:
            instructions.append((int(match[1], 16), match[2].lower(), match[3].lower()))
    hints = set()
    for i, (address, op, operands) in enumerate(instructions):
        if op.startswith("rep") and re.search(r"\bmovs[bwdq]?\b", operands):
            hints.add("repeat-copy instruction")
        if not (op.startswith("j") or op.startswith("loop")):
            continue
        target = re.match(r"(?:0x)?([0-9a-f]+)\b", operands)
        if not target or int(target[1], 16) >= address:
            continue
        start = int(target[1], 16)
        body = [(o, a) for pc, o, a in instructions[:i+1] if start <= pc <= address]
        if len(body) < 3:
            continue
        bit_ops = sum(o in {"shr", "shl", "sar", "and", "or", "xor", "bextr", "bzhi", "bt", "ror", "rol"} for o, _ in body)
        indexed = any("[" in a and ("*" in a or "+" in a) for _, a in body)
        loads = any(o.startswith("mov") and re.search(r",\s*(?:byte ptr\s*)?\[", a) for o, a in body)
        stores = any(o.startswith("mov") and re.search(r"^(?:byte ptr\s*)?\[", a) for o, a in body)
        if bit_ops >= 3 and indexed:
            hints.add("backward branch with bit operations/indexed memory (bit-reader or table loop)")
        if loads and stores:
            hints.add("backward branch with memory loads/stores (copy loop)")
    return sorted(hints)


def inspect_hot(file, start, end):
    if not file or not shutil.which("objdump"):
        return []
    # The loader maps ELF p_vaddr at module base; disassemble offsets as
    # ELF virtual addresses. Limit the window; never persist title code.
    try:
        result = subprocess.run(["objdump", "-d", "-M", "intel", "--no-show-raw-insn",
                                 f"--start-address={max(0, start - 64)}", f"--stop-address={min(end, start + 2048)}", str(file)],
                                capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        return []
    return loop_hints(result.stdout) if result.returncode == 0 else []


def report(samples, modules, directory, limit=30):
    index = ModuleIndex(modules)
    files = module_files(directory, modules)
    cache = {}
    total = Counter()
    guest = Counter()
    hot = Counter()
    host_hot = Counter()
    names = {}
    for s in samples:
        names[s.tid] = s.comm
        total[s.tid] += s.period
        module = index.find(s.ip)
        if module is None:
            symbol = s.symbol if s.symbol not in {"", "[unknown]", "unknown"} else f"ip 0x{s.ip:x}"
            host_hot[(s.tid, s.dso, symbol)] += s.period
            continue
        guest[s.tid] += s.period
        offset = s.ip - module.base
        if module.file not in cache:
            syms = symbols_for(files.get(module.file.casefold()))
            cache[module.file] = syms, [v[0] for v in syms]
        syms, starts = cache[module.file]
        resolved = symbol_at(syms, starts, offset)
        if resolved:
            start, end, name = resolved
            kind = "function"
        else:
            start = offset & ~0xff
            end = min(start + 0x100, module.size)
            name = s.symbol if s.symbol not in {"", "[unknown]", "unknown"} else "stripped region"
            kind = "region"
        hot[(module.file, start, end, name, kind)] += s.period
    total_cpu = sum(total.values())
    guest_cpu = sum(guest.values())
    if not total_cpu:
        raise ValueError("no matching cpu-clock samples; inspect perf-script.txt")
    lines = ["Asset CPU sampling (sampled userspace CPU time, not frame wall time)",
             f"Total sampled CPU: {total_cpu / 1e9:.3f} s; guest module IPs: {guest_cpu / 1e9:.3f} s ({100*guest_cpu/total_cpu:.1f}%)",
             "Threads with guest code samples (TID, name, total CPU s, guest CPU s):"]
    for tid, cost in guest.most_common():
        lines.append(f"  {tid:7d}  {names[tid]:20s} {total[tid]/1e9:8.3f} {cost/1e9:8.3f}")
    lines.append("Other sampled threads (host work or guest threads entirely in HLE during sample):")
    for tid, cost in total.most_common(limit):
        if tid not in guest:
            lines.append(f"  {tid:7d}  {names[tid]:20s} {cost/1e9:8.3f}")
    lines.append("Hot guest functions / stripped 256-byte regions (percent of guest CPU, module offset):")
    for (module, start, end, name, kind), cost in hot.most_common(limit):
        hints = ["decoder-like symbol"] if CODEC.search(name) else []
        hints += inspect_hot(files.get(module.casefold()), start, end)
        label = f"; hints: {', '.join(hints)}" if hints else ""
        lines.append(f"  {100*cost/max(1,guest_cpu):6.2f}% {cost/1e9:7.3f}s {module}+0x{start:x}..0x{end:x} {name} [{kind}]{label}")
    host_on_guest = Counter()
    for (tid, dso, symbol), cost in host_hot.items():
        if tid in guest:
            host_on_guest[(dso, symbol)] += cost
    lines.append("Hot host functions sampled on threads with guest code (HLE/runtime CPU):")
    for (dso, symbol), cost in host_on_guest.most_common(limit):
        lines.append(f"  {cost/1e9:7.3f}s {dso} {symbol}")
    lines.append("Heuristics identify investigation candidates, not codecs: copy/bit loops also occur in unrelated work. Stripped regions are not function boundaries.")
    if not files:
        lines.append("No matching readable module files supplied; only loader offsets and symbol-name hints are available.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Start the game with DS_IO_DETAIL=1 for per-thread archive counters; sample iostat before and after the same driving window. Only run on the rig when the main session releases it.")
    parser.add_argument("--pid", required=True, type=int, help="PID of the user's already-running game")
    parser.add_argument("--log", required=True, type=Path, help="prism5.log for this run")
    parser.add_argument("--output", required=True, type=Path, help="new directory outside the source tree")
    parser.add_argument("--modules-dir", type=Path, help="optional own decrypted ELF eboot/prx folder for function symbols and loop hints")
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()
    try:
        if not 1 <= args.seconds <= 120 or not 1 <= args.limit <= 100:
            raise ValueError("seconds must be 1..120 and limit 1..100")
        if args.pid <= 0 or (Path("/proc") / str(args.pid)).stat().st_uid != os.geteuid():
            raise ValueError("PID must be a process owned by this user")
        if not args.log.is_file():
            raise ValueError("current game log is missing")
        if args.modules_dir is not None and not args.modules_dir.is_dir():
            raise ValueError("modules-dir must be an existing directory")
        if not shutil.which("perf"):
            raise ValueError("perf is missing; install it on the profiling host")
        output = args.output.resolve()
        if output.is_relative_to(Path(__file__).resolve().parents[1]):
            raise ValueError("keep game profiles outside the source tree")
        output.mkdir(parents=True, exist_ok=False)
        with (output / "perf-record.log").open("w") as log:
            result = subprocess.run(["perf", "record", "--clockid", "mono", "-e", "cpu-clock:u", "-F", "199",
                                     "--call-graph", "dwarf,16384", "-p", str(args.pid), "-o", str(output / "perf.data"),
                                     "--", "sleep", str(args.seconds)], stdout=log, stderr=subprocess.STDOUT,
                                    timeout=args.seconds+15)
        if result.returncode:
            raise ValueError(f"perf record failed ({result.returncode}); see perf-record.log (no sudo or sysctl changes)")
        with (output / "perf-script.txt").open("w") as out, (output / "perf-script.log").open("w") as log:
            subprocess.run(["perf", "script", "-G", "--ns", "-F", "comm,pid,tid,time,period,event,ip,sym,dso", "-i", str(output / "perf.data")],
                           stdout=out, stderr=log, check=True, timeout=60)
        modules = modules_from_log(args.log.read_text(errors="replace"))
        if not modules:
            raise ValueError("no loader module mappings found in game log; cannot identify guest offsets")
        with (output / "perf-script.txt").open() as script:
            text = report(samples_from_perf(script), modules, args.modules_dir, args.limit)
        (output / "asset-cpu-top.txt").write_text(text)
        print(text, end="")
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"asset profiling failed: {error}\n")


if __name__ == "__main__":
    main()
