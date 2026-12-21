#!/usr/bin/env python3
"""Check RDNA4 host code with LLVM MC before admitting a GPU diagnostic.

Mesa encodes unused VOP3/VOP3P sources as inline zero. LLVM's RDNA4 decoder
may reject that encoding, and its assembler emits reserved fields as zero.
Canonicalize only metadata-proved unused sources and their packed selectors in
a private validation copy, then require exact MC reassembly of the whole copy.
The input executable is never changed. With --source-listing, also assemble
the prepared guest VOP3P instructions independently and compare their used
high-half selectors in instruction order.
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


def opcode_counts(mesa_path, gfx):
    """Mirror the pinned Mesa assembler's VOP3 promotion and source counts."""
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("aco_opcodes", mesa_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fmt = module.Format
    counts = collections.defaultdict(set)
    packed = collections.defaultdict(set)
    packed_names = set()
    promotion = {fmt.VOP1: 0x180, fmt.VOP2: 0x100, fmt.VOPC: 0, fmt.VOP3: 0}
    for instr in module.instructions.values():
        opcode = instr.op.gfx12 if gfx == 'gfx1201' else instr.op.gfx11
        if opcode < 0:
            continue
        if instr.format == fmt.VOP3P:
            packed_names.add(instr.name)
            packed[opcode].add(len(instr.operands))
            continue
        if instr.format not in promotion:
            continue
        opcode += promotion[instr.format]
        num_operands = len(instr.operands)
        if instr.name == "v_writelane_b32_e64":
            num_operands = 2
        elif instr.name == "v_swap_b16":
            num_operands = 1
        counts[opcode].add(num_operands)
    if gfx == "gfx1201":
        packed_names.update(("v_pk_min_num_f16", "v_pk_max_num_f16"))
    return counts, packed, packed_names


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


def decode(data, wave, lib, counts, packed, gfx):
    attr = f"+wavefrontsize{wave},-wavefrontsize{96 - wave}"
    ctx = lib.LLVMCreateDisasmCPUFeatures(
        b"amdgcn-amd-amdhsa", gfx.encode(), attr.encode(), None, 0, None, None
    )
    if not ctx:
        raise ValueError(f"cannot initialize {gfx} decoder")
    # Use the full remaining span. Some LLVM AMD decoders crash on a truncated
    # instruction, so probing successive short input widths is unsafe.
    buf = (C.c_uint8 * len(data)).from_buffer_copy(data)
    out = C.create_string_buffer(4096)
    pc = 0
    normalized = 0
    asm = []
    selectors = []
    try:
        while pc < len(data):
            ptr = C.cast(C.byref(buf, pc), C.POINTER(C.c_uint8))
            if pc + 8 <= len(data):
                word0, word1 = struct.unpack_from("<II", buf, pc)
                if word0 >> 26 == 0x3e:
                    # GFX11+ export sources for disabled channels are unused;
                    # Mesa encodes undefined VGPRs while LLVM prints "off".
                    mask = word0 & 15
                    canonical1 = word1
                    for channel in range(4):
                        if not mask & (1 << channel):
                            canonical1 &= ~(255 << (8 * channel))
                    if canonical1 != word1:
                        struct.pack_into("<I", buf, pc+4, canonical1)
                        normalized += 1
                if gfx == "gfx1151" and word0 >> 26 in (0x38, 0x3a) and not word1 & (3 << 22):
                    # GFX11 MUBUF/MTBUF VADDR is disabled when both OFFEN
                    # and IDXEN are zero. Mesa can encode an undefined
                    # register there; LLVM reassembles the printed "off" as 0.
                    if word1 & 255:
                        struct.pack_into("<I", buf, pc+4, word1 & ~255)
                        normalized += 1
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
            word0 = struct.unpack_from("<I", data, pc)[0]
            # GFX1201 interpolation and parameter loads share the top six
            # encoding bits with VOP3P, but have no packed source selectors.
            # Require the exact decoded instruction family and instruction
            # size; their full words still undergo the normal MC round-trip.
            mnemonic = line.split(None, 1)[0]
            interpolation = gfx == "gfx1201" and (
                (word0 >> 24 == 0xce and size == 4 and mnemonic == "ds_param_load")
                or (word0 >> 24 == 0xcd and size == 8 and mnemonic in ("v_interp_p10_f32", "v_interp_p2_f32"))
            )
            if word0 >> 26 == 0x33 and not interpolation:
                opcode = (word0 >> 16) & 0x7f
                if size < 8:
                    raise ValueError(f"truncated VOP3P at {pc:#x}")
                word1 = struct.unpack_from("<I", data, pc + 4)[0]
                possible_counts = packed.get(opcode, set())
                if len(possible_counts) != 1:
                    raise ValueError(f"unknown VOP3P source count at {pc:#x}")
                mask = (1 << min(3, next(iter(possible_counts)))) - 1
                high = (((word0 >> 14) & 1) << 2) | ((word1 >> 27) & 3)
                selectors.append((opcode, high & mask))
            pc += size
        return asm, bytes(buf), normalized, selectors
    finally:
        lib.LLVMDisasmDispose(ctx)


def assemble(args, directory, lines):
    folder = pathlib.Path(directory)
    source = folder / "program.s"
    obj = folder / "program.o"
    raw = folder / "program.bin"
    source.write_text(".text\n" + "\n".join(lines) + "\n")
    attr = f"+wavefrontsize{args.wave},-wavefrontsize{96 - args.wave}"
    wrapper = [args.tool_wrapper] if args.tool_wrapper else []
    env = dict(os.environ, NT_DIR=directory)
    result = subprocess.run(
        wrapper + [args.llvm_mc, "-triple=amdgcn", f"-mcpu={args.gfx}", f"-mattr={attr}",
                   "-filetype=obj", str(source), "-o", str(obj)],
        env=env, capture_output=True, text=True, timeout=60
    )
    if result.returncode:
        raise ValueError(result.stderr[:1500])
    subprocess.run(
        wrapper + [args.llvm_objcopy, "-O", "binary", "--only-section=.text", str(obj), str(raw)],
        env=env, capture_output=True, check=True, timeout=60
    )
    return raw.read_bytes()


def validate(args):
    data = args.binary.read_bytes()
    if not data or len(data) % 4:
        raise ValueError("host binary must contain complete instruction dwords")
    lib = load_llvm(args.llvm_lib)
    counts, packed, packed_names = opcode_counts(args.mesa_opcodes, args.gfx)
    asm, canonical, normalized, selectors = decode(data, args.wave, lib, counts, packed, args.gfx)
    with tempfile.TemporaryDirectory(prefix="host-isa-", dir=args.binary.parent) as directory:
        assembled = assemble(args, directory, asm)
        # LLVM may assemble an unused source using the original inline-zero
        # encoding even though its decoder only accepts the reserved-zero
        # form. Accept differences solely in metadata-proved dead bits.
        if len(assembled) != len(canonical) or any((a ^ c) & ~(o ^ c) for a, c, o in zip(assembled, canonical, data)):
            offset = next((i for i, (a, c, o) in enumerate(zip(assembled, canonical, data)) if (a ^ c) & ~(o ^ c)),
                          min(len(assembled), len(canonical)))
            raise ValueError(f"reassembly differs at {offset:#x}, bytes {len(assembled)} vs {len(canonical)}")
        if args.source_listing:
            source_lines = [
                line.strip() for line in args.source_listing.read_text().splitlines()
                if line.strip() and line.strip().split()[0] in packed_names
            ]
            if len(source_lines) != len(selectors):
                raise ValueError(f"VOP3P count differs: source {len(source_lines)}, host {len(selectors)}")
            if source_lines:
                expected_code = assemble(args, directory, source_lines)
                _, _, _, expected = decode(expected_code, args.wave, lib, counts, packed, args.gfx)
                for index, (guest, host) in enumerate(zip(expected, selectors, strict=True)):
                    if guest != host:
                        raise ValueError(f"VOP3P source {index + 1}: {source_lines[index]}: "
                                         f"LLVM opcode/high {guest}, host {host}")
    return len(asm), len(data), normalized, len(selectors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=lambda p: pathlib.Path(p).resolve())
    parser.add_argument("--gfx", choices=("gfx1151", "gfx1201"), default="gfx1201")
    parser.add_argument("--wave", type=int, choices=(32, 64), required=True)
    parser.add_argument("--mesa-opcodes", type=pathlib.Path, required=True,
                        help="aco_opcodes.py from the exact Mesa source used to assemble this binary")
    parser.add_argument("--source-listing", type=pathlib.Path,
                        help="Prepared guest listing before ACO lift; compare every VOP3P used high selector against LLVM MC")
    parser.add_argument("--llvm-lib", default="libLLVM.so.21.1")
    parser.add_argument("--llvm-mc", default="llvm-mc")
    parser.add_argument("--llvm-objcopy", default="llvm-objcopy")
    parser.add_argument("--tool-wrapper", help="Optional executable prefix, e.g. a build container wrapper")
    args = parser.parse_args()
    try:
        count, size, normalized, selectors = validate(args)
    except Exception as error:
        print(f"{args.binary.name}: REFUSED: {error}", file=sys.stderr)
        return 1
    print(f"{args.binary.name}: PASS {count} instructions, {size} bytes, {normalized} unused-field normalizations")
    if args.source_listing:
        print(f"PASS {selectors} VOP3P source selector comparisons")
    return 0


if __name__ == "__main__":
    sys.exit(main())
