#!/usr/bin/env python3
"""Generates data/gfx1013-isa.txt, the PS5 GPU's (gfx1013) instruction reference that
`cargo test -p rdna coverage_report -- --ignored` (crates/rdna/src/coverage) measures PriSm5's shader support against.

Usage: tools/gen-isa-ref.py amdgpu_isa_rdna1.xml amdgpu_isa_rdna2.xml > data/gfx1013-isa.txt

Sources:
  - AMD's machine-readable RDNA1 ISA (MIT; https://gpuopen.com/machine-readable-isa/): every
    instruction encoding and opcode, and which variant forms (literal, DPP16, DPP8, SDWA, NSA)
    each opcode has.
  - AMD's machine-readable RDNA2 ISA: only the ray-tracing BVH image instructions, which gfx1013
    adds to the RDNA1 baseline (LLVM: FeatureGFX10_AEncoding).
  - crates/rdna/src/tables.rs (from Mesa's aco_opcodes.py): gfx10 opcodes the AMD RDNA1 document
    leaves out but the hardware and LLVM's gfx1013 target have (scalar stores and atomics, cache
    writeback / discard, DS *_src2, v_mul_lo_i32 and the like). Opcodes that are gfx10.3 or
    gfx1011/1012 only (dot products, *_csub, *_addtid, the legacy FMAs) are left out.

A row is one (encoding, opcode): `enc opcode name source forms`. Rows are keyed by opcode, not
name: AMD and Mesa spell some instructions differently (v_add_nc_u32 / v_add_u32).
"""
import hashlib
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# AMD encoding name -> (PriSm5 encoding, variant form it adds or None for the base form).
BASE = {
    "ENC_SOP1": "sop1", "ENC_SOP2": "sop2", "ENC_SOPK": "sopk", "ENC_SOPC": "sopc", "ENC_SOPP": "sopp",
    "ENC_SMEM": "smem", "ENC_VOP1": "vop1", "ENC_VOP2": "vop2", "ENC_VOPC": "vopc", "ENC_VOP3": "vop3",
    "VOP3_SDST_ENC": "vop3", "ENC_VOP3P": "vop3p", "ENC_VINTRP": "vintrp", "ENC_DS": "ds",
    "ENC_MUBUF": "mubuf", "ENC_MTBUF": "mtbuf", "ENC_MIMG": "mimg", "ENC_EXP": "exp",
    "ENC_FLAT": "flat", "ENC_FLAT_GLBL": "global", "ENC_FLAT_SCRATCH": "scratch",
}
VARIANT = [
    (r"^(SOP1|SOP2|SOPC|SOPK)_INST_LITERAL$", "lit"),
    (r"^(VOP1|VOP2|VOPC|VOP3|VOP3P|VOP3_SDST_ENC)_INST_LITERAL$", "lit"),
    (r"^(VOP1|VOP2)_VOP_DPP16$", "dpp16"),
    (r"^(VOP1|VOP2)_VOP_DPP8$", "dpp8"),
    (r"^(VOP1|VOP2|VOPC)_VOP_SDWA(_SDST_ENC)?$", "sdwa"),
    (r"^MIMG_NSA[123]$", "nsa"),
]
# Which base encoding a variant belongs to.
VARIANT_BASE = {"SOP1": "sop1", "SOP2": "sop2", "SOPC": "sopc", "SOPK": "sopk", "VOP1": "vop1", "VOP2": "vop2",
                "VOPC": "vopc", "VOP3": "vop3", "VOP3P": "vop3p", "VOP3_SDST_ENC": "vop3", "MIMG": "mimg"}
# tables.rs table -> encoding.
MESA = {"SOP2": "sop2", "SOPK": "sopk", "SOP1": "sop1", "SOPC": "sopc", "SOPP": "sopp", "SMEM": "smem",
        "VOP2": "vop2", "VOP1": "vop1", "VOPC": "vopc", "VOP3P": "vop3p", "VINTRP": "vintrp", "VOP3": "vop3",
        "DS": "ds", "MUBUF": "mubuf", "MTBUF": "mtbuf", "MIMG": "mimg", "FLAT": "flat", "GLOBAL": "global",
        "SCRATCH": "scratch", "EXP": "exp"}
# Mesa's gfx10 opcodes that gfx1013 lacks (LLVM: gfx10.3 B encoding, gfx1011/1012 dot features).
NOT_GFX1013 = re.compile(r"^(v_dot\d|v_dot2c|v_dot4c|.*_csub$|.*_addtid$|v_fmac_legacy_f32|v_fma_legacy_f32)")
ORDER = ["sop2", "sopk", "sop1", "sopc", "sopp", "smem", "vop2", "vop1", "vopc", "vop3", "vop3p", "vintrp",
         "ds", "mubuf", "mtbuf", "mimg", "exp", "flat", "global", "scratch"]


def xml_rows(path, only=None):
    text = Path(path).read_bytes()
    root = ET.fromstring(text)
    rows = {}  # (enc, op) -> [name, forms]
    for ins in root.iter("Instruction"):
        name = ins.findtext("InstructionName").lower()
        if only and not only(name):
            continue
        for e in ins.iter("InstructionEncoding"):
            en, op = e.findtext("EncodingName"), int(e.findtext("Opcode"))
            if en in BASE:
                # VOP3_SDST_ENC with a literal is a variant; the bare one is a base form.
                rows.setdefault((BASE[en], op), [name, set()])
                continue
            for pat, form in VARIANT:
                m = re.match(pat, en)
                if m:
                    base = "mimg" if form == "nsa" else VARIANT_BASE[m.group(1)]
                    rows.setdefault((base, op), [name, set()])[1].add(form)
                    break
            else:
                if en not in ("SOPK_INST_LITERAL",):
                    sys.exit(f"unknown AMD encoding {en} ({name})")
                rows.setdefault(("sopk", op), [name, set()])[1].add("lit")
    copyright = root.findtext(".//Copyright")
    release = root.findtext(".//ReleaseDate")
    return rows, hashlib.sha256(text).hexdigest(), copyright, release


def mesa_rows(tables_rs):
    src = Path(tables_rs).read_text()
    rows = {}
    for m in re.finditer(r"pub const (\w+): Table = &\[(.*?)\];", src, re.S):
        enc = MESA[m.group(1)]
        for op, name in re.findall(r'\((0x[0-9a-f]+), "(\w+)"\)', m.group(2)):
            rows[(enc, int(op, 16))] = name
    return rows


def main():
    rdna1, rdna2 = sys.argv[1], sys.argv[2]
    repo = Path(__file__).resolve().parent.parent
    rows1, h1, copyright, release = xml_rows(rdna1)
    rows2, h2, _, _ = xml_rows(rdna2, only=lambda n: "bvh" in n)
    out = {k: (v[0], "rdna1", v[1]) for k, v in rows1.items()}
    for k, v in rows2.items():
        out.setdefault(k, (v[0], "rdna2", v[1]))
    # A name AMD places at another opcode of the encoding is AMD's (Mesa had s_ttracedata_imm
    # at 0x26; AMD and LLVM: 0x28).
    amd_names = {(k[0], v[0]) for k, v in out.items()}
    for k, name in mesa_rows(repo / "crates/rdna/src/tables.rs").items():
        if k not in out and not NOT_GFX1013.match(name) and (k[0], name) not in amd_names:
            out[k] = (name, "gfx10", set())
    print("# gfx1013 (PS5 GPU) instruction reference: one row per (encoding, opcode).")
    print("# Generated by tools/gen-isa-ref.py; do not edit by hand.")
    print("#")
    print("# Columns: encoding opcode name source forms")
    print("#   source: rdna1 = AMD RDNA1 ISA; rdna2 = AMD RDNA2 ISA (BVH, which gfx1013 adds);")
    print("#           gfx10 = in gfx10 hardware and LLVM's gfx1013 target but not AMD's RDNA1 document")
    print("#   forms:  variant forms the opcode also has (lit, dpp16, dpp8, sdwa, nsa); - for none")
    print("#")
    print(f"# AMD machine-readable ISA, release {release}:")
    print(f"#   amdgpu_isa_rdna1.xml sha256 {h1}")
    print(f"#   amdgpu_isa_rdna2.xml sha256 {h2}")
    print("# gfx10 rows: crates/rdna/src/tables.rs (Mesa aco_opcodes.py, MIT)")
    print("#")
    print(f"# The AMD data is {copyright} Published under the MIT licence:")
    print("# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and")
    print("# associated documentation files (the \"Software\"), to deal in the Software without restriction,")
    print("# including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,")
    print("# and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so,")
    print("# subject to the following conditions: The above copyright notice and this permission notice shall be")
    print("# included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED \"AS IS\",")
    print("# WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF")
    print("# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR")
    print("# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF")
    print("# CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR")
    print("# OTHER DEALINGS IN THE SOFTWARE.")
    for (enc, op) in sorted(out, key=lambda k: (ORDER.index(k[0]), k[1])):
        name, src, forms = out[(enc, op)]
        print(f"{enc} {op} {name} {src} {','.join(sorted(forms)) or '-'}")


if __name__ == "__main__":
    main()
