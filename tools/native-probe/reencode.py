#!/usr/bin/env python3
"""E2 hand re-encoder: a PS5 (gfx1013, wave64) compute program -> host gfx11 assembly.

Input: llvm-mc's disassembly of the guest program with encodings (dis.sh). Output: assembly for
`llvm-mc -mcpu=gfx11xx -mattr=+wavefrontsize64` plus the extra VGPRs the rewrites need.

Rewrites (gfx10.1 -> gfx11):
  - branches: numeric dword offsets -> labels (instruction sizes change);
  - s_inst_prefetch / s_code_end dropped;
  - SDWA (absent on gfx11): sub-dword source selects become v_bfe/v_and/v_lshr into a temp VGPR,
    the operation its VOP3 (_e64) form; dst_sel other than DWORD is refused;
  - v_mad_f32 / v_mac_f32 / v_madmk_f32 / v_madak_f32 (unfused, absent on gfx11): v_mul_f32 into a
    temp VGPR, then v_add_f32 (two roundings, as the guest's);
  - waits stay symbolic (llvm-mc encodes them per target); hazards are not handled here (E3: ACO).
"""
import re, sys

def parse(path):
    insts = []
    for line in open(path):
        m = re.match(r'\s+(\S+)\s*(.*?)\s*; encoding: \[(.*)\]', line)
        if not m:
            continue
        enc = bytes(int(x, 16) for x in m.group(3).split(','))
        insts.append([m.group(1), m.group(2).strip(), len(enc), enc])
    return insts

def split_ops(s):
    """Operands (comma separated, not inside brackets) and trailing modifiers (space separated)."""
    ops, cur, depth = [], '', 0
    for ch in s:
        if ch in '[(':
            depth += 1
        elif ch in '])':
            depth -= 1
        if ch == ',' and depth == 0:
            ops.append(cur.strip())
            cur = ''
        else:
            cur += ch
    ops.append(cur.strip())
    # the last operand may carry space-separated modifiers (e.g. "v2 clamp dst_sel:DWORD")
    last = ops[-1].split()
    mods = []
    if last:
        # an operand like "-|v18|" has no spaces; modifiers follow it
        ops[-1] = last[0]
        mods = last[1:]
    return [o for o in ops if o != ''], mods

def max_vgpr(insts):
    m = -1
    for _, ops, _, _ in insts:
        for a, b in re.findall(r'v\[(\d+):(\d+)\]', ops):
            m = max(m, int(b))
        for a in re.findall(r'(?<![\w\[:])v(\d+)\b', ops):
            m = max(m, int(a))
    return m

SEL_SHIFT = {'BYTE_0': (0, 8), 'BYTE_1': (8, 8), 'BYTE_2': (16, 8), 'BYTE_3': (24, 8), 'WORD_0': (0, 16), 'WORD_1': (16, 16)}

def strip_mods(op):
    """'-|v18|' -> ('-|', 'v18', '|'); 'sext(v1)' -> sext flag."""
    sext = False
    m = re.match(r'^sext\((.*)\)$', op)
    if m:
        sext, op = True, m.group(1)
    m = re.match(r'^(-?\|?)(.*?)(\|?)$', op)
    return m.group(1), m.group(2), m.group(3), sext

def convert(insts):
    out = []
    tmp0 = max_vgpr(insts) + 1
    used_tmp = 0
    # pcs and branch targets
    pcs, pc = [], 0
    for ins in insts:
        pcs.append(pc)
        pc += ins[2]
    targets = {}
    for i, (mn, ops, n, _) in enumerate(insts):
        if mn.startswith('s_cbranch') or mn == 's_branch':
            off = int(ops.split()[0])
            if off >= 0x8000:
                off -= 0x10000
            t = pcs[i] + 4 + off * 4
            targets.setdefault(t, 'L%x' % t)
    last = max(i for i, x in enumerate(insts) if x[0] == 's_endpgm')
    for i, (mn, ops, n, enc) in enumerate(insts[: last + 1]):
        if pcs[i] in targets:
            out.append(targets[pcs[i]] + ':')
        if mn in ('s_inst_prefetch', 's_code_end'):
            continue
        if mn.startswith('s_cbranch') or mn == 's_branch':
            off = int(ops.split()[0])
            if off >= 0x8000:
                off -= 0x10000
            out.append('  %s %s' % (mn, targets[pcs[i] + 4 + off * 4]))
            continue
        if mn == 'v_interp_p2_f16':
            # LLVM's gfx1013 listing omits the destination half bit. Preserve
            # it explicitly in the intermediate listing for the ACO lift.
            w0 = int.from_bytes(enc[:4], 'little')
            ops += ' dst_half:%d' % ((w0 >> 14) & 1)
            if w0 & (1 << 15) and 'clamp' not in ops.split():
                ops += ' clamp'
        if mn.endswith('_sdwa'):
            base = mn[: -len('_sdwa')]
            opl, mods = split_ops(ops)
            sels = {}
            keep = []
            for md in mods:
                k, _, v = md.partition(':')
                if k in ('dst_sel', 'dst_unused', 'src0_sel', 'src1_sel'):
                    sels[k] = v
                else:
                    keep.append(md)
            dsel = sels.get('dst_sel', 'DWORD')
            dunused = sels.get('dst_unused', 'UNUSED_PAD')
            if dsel != 'DWORD' and dunused == 'UNUSED_SEXT':
                raise SystemExit('dst_unused SEXT unsupported: %s %s' % (mn, ops))
            is_cmp = base.startswith('v_cmp')
            nsrc0 = 1 if is_cmp else 1  # index of src0 in opl
            srcs = opl[1:]
            # v_cndmask_b32: last operand is the mask (vcc), not a src with a select
            pre = []
            t = 0
            for si in range(min(2, len(srcs))):
                sel = sels.get('src%d_sel' % si, 'DWORD')
                if sel == 'DWORD':
                    continue
                neg, reg, abs_, sext = strip_mods(srcs[si])
                sh, w = SEL_SHIFT[sel]
                tv = 'v%d' % (tmp0 + t)
                t += 1
                pre.append('  %s %s, %s, %d, %d' % ('v_bfe_i32' if sext else 'v_bfe_u32', tv, reg, sh, w))
                srcs[si] = neg + tv + abs_
            used_tmp = max(used_tmp, t)
            if dsel != 'DWORD':
                # sub-dword destination: the result into a temp, then shifted into its field and merged
                # (UNUSED_PRESERVE: v_bfi_b32 keeps the other bits of the destination; UNUSED_PAD: zeros)
                sh, w = SEL_SHIFT[dsel]
                mask = ((1 << w) - 1) << sh
                rv = 'v%d' % (tmp0 + t)
                used_tmp = max(used_tmp, t + 1)
                out.extend(pre)
                d = opl[0]
                if base == 'v_mov_b32':
                    val = srcs[0]
                else:
                    out.append('  %s_e64 %s%s' % (base, ', '.join([rv] + srcs), (' ' + ' '.join(keep)) if keep else ''))
                    val = rv
                if sh:
                    out.append('  v_lshlrev_b32_e64 %s, %d, %s' % (rv, sh, val))
                    val = rv
                if dunused == 'UNUSED_PRESERVE':
                    out.append('  v_bfi_b32 %s, 0x%x, %s, %s' % (d, mask, val, d))
                else:
                    out.append('  v_and_b32_e64 %s, 0x%x, %s' % (d, mask, val))
                continue
            if base == 'v_mov_b32' and pre:
                # the select is the whole operation
                out.extend(p.replace(' v%d,' % tmp0, ' %s,' % opl[0], 1) if j == len(pre) - 1 else p for j, p in enumerate(pre))
                continue
            out.extend(pre)
            out.append('  %s_e64 %s%s' % (base, ', '.join([opl[0]] + srcs), (' ' + ' '.join(keep)) if keep else ''))
            continue
        if mn in ('v_mad_f32', 'v_mac_f32_e32', 'v_mac_f32_e64', 'v_madmk_f32', 'v_madak_f32'):
            opl, mods = split_ops(ops)
            d = opl[0]
            if mn == 'v_mad_f32':
                a, b, c = opl[1], opl[2], opl[3]
            elif mn.startswith('v_mac'):
                a, b, c = opl[1], opl[2], d
            elif mn == 'v_madmk_f32':
                a, b, c = opl[1], opl[2], opl[3]  # d = a * K + c, K printed second
            else:
                a, b, c = opl[1], opl[2], opl[3]  # d = a * b + K
            tv = 'v%d' % tmp0
            used_tmp = max(used_tmp, 1)
            out.append('  v_mul_f32_e64 %s, %s, %s' % (tv, a, b))
            out.append('  v_add_f32_e64 %s, %s, %s%s' % (d, tv, c, (' ' + ' '.join(mods)) if mods else ''))
            continue
        out.append('  %s %s' % (mn, ops))
    return out, tmp0 + used_tmp

GAP_RE = re.compile(r'v_mov_b32 (v\d+), (v\d+) sdwa\(0x([0-9a-f]+)((?: neg0| abs0)*)\)$')

def fill_gaps(insts, rdnadis_path, bin_path):
    """llvm-mc skips encodings it rejects (e.g. v_mov_b32_sdwa with neg): every instruction rdnadis
    decodes at a pc the llvm listing does not have is translated from rdnadis's text."""
    rd = []
    for line in open(rdnadis_path):
        m = re.match(r'^([0-9a-f]{6}): (.*)$', line.rstrip())
        if m:
            rd.append((int(m.group(1), 16), m.group(2)))
    code = open(bin_path, 'rb').read()
    rd_next = {rd[i][0]: (rd[i + 1][0] if i + 1 < len(rd) else None) for i in range(len(rd))}
    rd_text = dict(rd)
    out, pc = [], 0
    for ins in insts:
        while code[pc:pc + ins[2]] != ins[3]:
            if pc not in rd_text:
                raise SystemExit('listing and binary diverge at %#x' % pc)
            t = rd_text[pc]
            size = rd_next[pc] - pc
            m = GAP_RE.match(t)
            sel = m and int(m.group(3), 16)
            # all selects DWORD (dst_sel 6, src0_sel 6), dst_unused pad
            if not m or (sel >> 8) & 0xff != 0x06 or (sel >> 16) & 0x7 != 0x6:
                raise SystemExit('llvm-mc skipped an instruction this script cannot translate: %#x %s' % (pc, t))
            neg, ab = 'neg0' in m.group(4), 'abs0' in m.group(4)
            if neg and ab:
                op = ('v_or_b32_e32', '0x80000000')
            elif neg:
                op = ('v_xor_b32_e32', '0x80000000')
            else:
                op = ('v_and_b32_e32', '0x7fffffff')
            out.append([op[0], '%s, %s, %s' % (m.group(1), op[1], m.group(2)), size, code[pc:pc + size]])
            sys.stderr.write('gap %#x: %s -> %s %s\n' % (pc, t, op[0], out[-1][1]))
            pc += size
        out.append(ins)
        pc += ins[2]
    return out

def main():
    insts = parse(sys.argv[1])
    if len(sys.argv) > 2:
        insts = fill_gaps(insts, sys.argv[2], sys.argv[3])
    out, nvgpr = convert(insts)
    print('// re-encoded from %s; VGPRs used: %d' % (sys.argv[1], nvgpr))
    print('\n'.join(out))
    sys.stderr.write('vgprs %d\n' % nvgpr)

if __name__ == '__main__':
    main()
