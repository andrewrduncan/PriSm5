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
        nbytes = len(m.group(3).split(','))
        insts.append([m.group(1), m.group(2).strip(), nbytes])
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
    for _, ops, _ in insts:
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
    for i, (mn, ops, n) in enumerate(insts):
        if mn.startswith('s_cbranch') or mn == 's_branch':
            off = int(ops.split()[0])
            if off >= 0x8000:
                off -= 0x10000
            t = pcs[i] + 4 + off * 4
            targets.setdefault(t, 'L%x' % t)
    last = max(i for i, x in enumerate(insts) if x[0] == 's_endpgm')
    for i, (mn, ops, n) in enumerate(insts[: last + 1]):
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
            if sels.get('dst_sel', 'DWORD') != 'DWORD':
                raise SystemExit('dst_sel %s unsupported: %s %s' % (sels['dst_sel'], mn, ops))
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

def main():
    insts = parse(sys.argv[1])
    out, nvgpr = convert(insts)
    print('// re-encoded from %s; VGPRs used: %d' % (sys.argv[1], nvgpr))
    print('\n'.join(out))
    sys.stderr.write('vgprs %d\n' % nvgpr)

if __name__ == '__main__':
    main()
