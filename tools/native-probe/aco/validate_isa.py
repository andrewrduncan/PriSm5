#!/usr/bin/env python3
"""Check RDNA4 host code with LLVM MC before admitting a GPU diagnostic.

Mesa encodes unused VOP3/VOP3P sources as inline zero. LLVM's RDNA4 decoder
may reject that encoding, and its assembler emits reserved fields as zero.
Canonicalize only metadata-proved unused sources and their packed selectors in
a private validation copy, then require exact MC reassembly of the whole copy.
The input executable is never changed.
"""

import argparse
import collections
import ctypes as C
import importlib.util
import os
import pathlib
import struct
import subprocess
import sys
import tempfile


def opcode_counts(mesa_path):
    """Mirror the pinned Mesa assembler's VOP3 promotion and source counts."""
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("aco_opcodes", mesa_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fmt = module.Format
    counts = collections.defaultdict(set)
    packed = collections.defaultdict(set)
    promotion = {fmt.VOP1: 0x180, fmt.VOP2: 0x100, fmt.VOPC: 0, fmt.VOP3: 0}
    for instr in module.instructions.values():
        if instr.op.gfx12 < 0:
            continue
        if instr.format == fmt.VOP3P:
            packed[instr.op.gfx12].add(len(instr.operands))
            continue
        if instr.format not in promotion:
            continue
        opcode = instr.op.gfx12 + promotion[instr.format]
        num_operands = len(instr.operands)
        if instr.name == "v_writelane_b32_e64":
            num_operands = 2
        elif instr.name == "v_swap_b16":
            num_operands = 1
        counts[opcode].add(num_operands)
    return counts, packed


def load_llvm(path):
    lib = C.CDLL(path)
    for symbol in ("LLVMInitializeAMDGPUTargetInfo", "LLVMInitializeAMDGPUTargetMC",
                   "LLVMInitializeAMDGPUDisassembler"):
        getattr(lib, symbol)()
    lib.LLVMCreateDisasmCPUFeatures.argtypes = [
        C.c_char_p, C.c_char_p, C.c_char_p, C.c_void_p, C.c_int, C.c_void_p, C.c_void_p
    ]
    lib.LLVMCreateDisasmCPUFeatures.restype = C.c_void_p
    lib.LLVMDisasmInstruction.argtypes = [
        C.c_void_p, C.POINTER(C.c_uint8), C.c_uint64, C.c_uint64, C.c_char_p, C.c_size_t
    ]
    lib.LLVMDisasmInstruction.restype = C.c_size_t
    lib.LLVMDisasmDispose.argtypes = [C.c_void_p]
    return lib


def canonicalize_unused_sources(buf, pc, counts, packed):
    """Return True only after normalizing known dead operand fields."""
    word0, word1 = struct.unpack_from("<II", buf, pc)
    prefix = word0 >> 26
    if prefix == 0x35:
        possible_counts = counts.get((word0 >> 16) & 0x3ff, set())
    elif prefix == 0x33:
        possible_counts = packed.get((word0 >> 16) & 0x7f, set())
    else:
        return False
    if len(possible_counts) != 1:
        return False
    unused = range(next(iter(possible_counts)), 3)
    if not unused or any(((word1 >> (9 * i)) & 511) not in (0, 128) for i in unused):
        return False

    canonical0, canonical1 = word0, word1
    for i in unused:
        canonical1 &= ~(511 << (9 * i))
        if prefix == 0x33:
            if i == 2:
                canonical0 |= 1 << 14
            else:
                canonical1 |= 1 << (27 + i)
    if (canonical0, canonical1) == (word0, word1):
        return False
    struct.pack_into("<II", buf, pc, canonical0, canonical1)
    return True


def decode(data, wave, lib, counts, packed):
    attr = f"+wavefrontsize{wave},-wavefrontsize{96 - wave}"
    ctx = lib.LLVMCreateDisasmCPUFeatures(
        b"amdgcn-amd-amdhsa", b"gfx1201", attr.encode(), None, 0, None, None
    )
    if not ctx:
        raise ValueError("cannot initialize gfx1201 decoder")
    # Use the full remaining span. Some LLVM AMD decoders crash on a truncated
    # instruction, so probing successive short input widths is unsafe.
    buf = (C.c_uint8 * len(data)).from_buffer_copy(data)
    out = C.create_string_buffer(4096)
    pc = 0
    normalized = 0
    asm = []
    try:
        while pc < len(data):
            ptr = C.cast(C.byref(buf, pc), C.POINTER(C.c_uint8))
            size = lib.LLVMDisasmInstruction(ctx, ptr, len(data) - pc, pc, out, len(out))
            if not size and pc + 8 <= len(data) and canonicalize_unused_sources(buf, pc, counts, packed):
                size = lib.LLVMDisasmInstruction(ctx, ptr, len(data) - pc, pc, out, len(out))
                if size < 8:
                    raise ValueError(f"invalid normalized VOP3 at {pc:#x}")
                normalized += 1
            if not size or size > len(data) - pc:
                raise ValueError(f"cannot decode instruction at {pc:#x}: {data[pc:pc + 8].hex()}")
            line = out.value.decode().strip()
            if line.startswith((".long", "<unknown>")):
                raise ValueError(f"invalid instruction at {pc:#x}")
            asm.append(line)
            pc += size
        return asm, bytes(buf), normalized
    finally:
        lib.LLVMDisasmDispose(ctx)


def validate(args):
    data = args.binary.read_bytes()
    if not data or len(data) % 4:
        raise ValueError("host binary must contain complete instruction dwords")
    lib = load_llvm(args.llvm_lib)
    counts, packed = opcode_counts(args.mesa_opcodes)
    asm, canonical, normalized = decode(data, args.wave, lib, counts, packed)
    attr = f"+wavefrontsize{args.wave},-wavefrontsize{96 - args.wave}"
    wrapper = [args.tool_wrapper] if args.tool_wrapper else []
    with tempfile.TemporaryDirectory(prefix="host-isa-", dir=args.binary.parent) as directory:
        folder = pathlib.Path(directory)
        source = folder / "program.s"
        obj = folder / "program.o"
        raw = folder / "program.bin"
        source.write_text(".text\n" + "\n".join(asm) + "\n")
        env = dict(os.environ, NT_DIR=directory)
        result = subprocess.run(
            wrapper + [args.llvm_mc, "-triple=amdgcn", "-mcpu=gfx1201", f"-mattr={attr}",
                       "-filetype=obj", str(source), "-o", str(obj)],
            env=env, capture_output=True, text=True, timeout=60
        )
        if result.returncode:
            raise ValueError(result.stderr[:1500])
        subprocess.run(
            wrapper + [args.llvm_objcopy, "-O", "binary", "--only-section=.text", str(obj), str(raw)],
            env=env, capture_output=True, check=True, timeout=60
        )
        assembled = raw.read_bytes()
        if assembled != canonical:
            offset = next((i for i, (a, b) in enumerate(zip(assembled, canonical)) if a != b),
                          min(len(assembled), len(canonical)))
            raise ValueError(f"reassembly differs at {offset:#x}, bytes {len(assembled)} vs {len(canonical)}")
    return len(asm), len(data), normalized


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=lambda p: pathlib.Path(p).resolve())
    parser.add_argument("--wave", type=int, choices=(32, 64), required=True)
    parser.add_argument("--mesa-opcodes", type=pathlib.Path, required=True,
                        help="aco_opcodes.py from the exact Mesa source used to assemble this binary")
    parser.add_argument("--llvm-lib", default="libLLVM.so.21.1")
    parser.add_argument("--llvm-mc", default="llvm-mc")
    parser.add_argument("--llvm-objcopy", default="llvm-objcopy")
    parser.add_argument("--tool-wrapper", help="Optional executable prefix, e.g. a build container wrapper")
    args = parser.parse_args()
    try:
        count, size, normalized = validate(args)
    except Exception as error:
        print(f"{args.binary.name}: REFUSED: {error}", file=sys.stderr)
        return 1
    print(f"{args.binary.name}: PASS {count} instructions, {size} bytes, {normalized} unused-field normalizations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
