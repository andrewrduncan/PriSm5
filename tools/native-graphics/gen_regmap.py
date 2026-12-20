#!/usr/bin/env python3
"""Guest gfx10.3 -> host register map for the native graphics re-emitter (DESIGN.md §9.2).

gen_regmap.py <mesa src/amd/registers> <host json, e.g. gfx115.json> [regsets.txt ...] > regmap_<host>.rs

Every context (0x28000..), SH (0xB000..) and UCONFIG (0x30000..) register of Mesa's gfx103.json is classified
against the host database:
  Copy        same offset, same name and field layout
  Moved(a)    same name and field layout at another host offset (VGT_* -> GE_* renames are matched by
              the table RENAMED below)
  Fields      same offset or a renamed host register whose fields differ: each guest field moves to the
              host field of the same name and width; guest fields the host lacks form the `lost` mask
              (nonzero lost bits in a value are reported by the re-emitter; semantic converters override)
  Drop        no host register: the reason is the guest feature it belonged to
With regsets files from DS_CAPTURE_REGS captures, registers titles were seen writing are marked SEEN, and a
summary of what a seen register needs goes to stderr."""
import json, sys, re

RENAMED = {  # gfx10.3 name -> gfx11 name (Mesa ac_cmdbuf / radv emit code)
    'VGT_MAX_VTX_INDX': 'GE_MAX_VTX_INDX', 'VGT_MIN_VTX_INDX': 'GE_MIN_VTX_INDX', 'VGT_INDX_OFFSET': 'GE_INDX_OFFSET',
    'VGT_MULTI_PRIM_IB_RESET_EN': 'GE_MULTI_PRIM_IB_RESET_EN', 'VGT_GS_OUT_PRIM_TYPE': 'VGT_GS_OUT_PRIM_TYPE',
    'CB_DCC_CONTROL': 'CB_FDCC_CONTROL', 'VGT_TF_PARAM': 'VGT_TF_PARAM',
}

def load(path):
    db = json.load(open(path))
    types = db['register_types']
    by_at, by_name = {}, {}
    for m in db['register_mappings']:
        at = m['map']['at']
        if not (0x28000 <= at < 0x29000 or 0xB000 <= at < 0xC000 or 0x30000 <= at < 0x32000):
            continue
        t = types.get(m.get('type_ref'), {}) if m.get('type_ref') else {}
        fields = tuple(sorted((f['name'], f['bits'][0], f['bits'][1]) for f in t.get('fields', [])))
        by_at[at] = (m['name'], fields)
        by_name.setdefault(m['name'], (at, fields))
    return by_at, by_name

def main():
    regdir, hostjson = sys.argv[1], sys.argv[2]
    g_at, _ = load(f'{regdir}/gfx103.json')
    h_at, h_name = load(f'{regdir}/{hostjson}')
    seen = {}
    for f in sys.argv[3:]:
        for l in open(f):
            m = re.match(r'\s+(0x[0-9a-f]+) (0x[0-9a-f]+)', l)
            if m:
                a = int(m.group(1), 16)
                seen.setdefault(a, set()).add(int(m.group(2), 16))
    rows, summary = [], {'Copy': 0, 'Moved': 0, 'Fields': 0, 'Drop': 0}
    seen_need = []
    for at in sorted(g_at):
        name, fields = g_at[at]
        hname = RENAMED.get(name, name)
        kind, arg, note = None, None, ''
        if at in h_at and h_at[at][0] == name and h_at[at][1] == fields:
            kind = 'Copy'
        elif hname in h_name:
            hat, hfields = h_name[hname]
            if hfields == fields:
                kind, arg = ('Copy', None) if hat == at else ('Moved', hat)
            else:
                gf = {f[0]: f[1:] for f in fields}
                hf = {f[0]: f[1:] for f in hfields}
                moves, lost, lost_names = [], 0, []
                for n, (a, b) in sorted(gf.items(), key=lambda x: x[1]):
                    w = b - a + 1
                    if n in hf and hf[n][1] - hf[n][0] + 1 == w:
                        moves.append((a, hf[n][0], w))
                    else:
                        lost |= ((1 << w) - 1) << a
                        lost_names.append(n)
                # Guest bits no guest field covers are lost too (never moved silently).
                covered = 0
                for a, b in gf.values():
                    covered |= ((1 << (b - a + 1)) - 1) << a
                lost |= 0xffffffff & ~covered
                # Merge adjacent unshifted moves into runs.
                runs = []
                for a, h, w in moves:
                    if runs and runs[-1][0] + runs[-1][2] == a and runs[-1][1] + runs[-1][2] == h:
                        runs[-1] = (runs[-1][0], runs[-1][1], runs[-1][2] + w)
                    else:
                        runs.append((a, h, w))
                kind, arg = 'Fields', (hat, runs, lost)
                note = ('lost ' + ' '.join(lost_names)) if lost_names else 'field moves/additions only'
                host_only = sorted(set(hf) - set(gf))
                if host_only:
                    note += '; host-only (zero) ' + ' '.join(host_only)
                note = note[:240]
        else:
            kind, note = 'Drop', 'no host register'
        summary[kind] += 1
        s = at in seen
        if s and kind != 'Copy':
            lost = arg[2] if kind == 'Fields' else (0xffffffff if kind == 'Drop' else 0)
            bad = sorted(v for v in seen[at] if v & lost)
            seen_need.append(f'{kind:6s} {at:#07x} {name}: {len(seen[at])} values, {len(bad)} with lost bits {[hex(v) for v in bad[:3]]} {note}')
        rows.append((at, kind, arg, name, s, note))
    print('// Generated by tools/native-graphics/gen_regmap.py from Mesa src/amd/registers (gfx103.json ->', hostjson + ').')
    print('// Do not edit: regenerate. SEEN: written by a title in the regsets the table was generated with.')
    print('use super::Map;')
    print()
    print('pub static MAP: &[(u32, Map)] = &[')
    for at, kind, arg, name, s, note in rows:
        if kind == 'Fields':
            hat, runs, lost = arg
            val = f'Map::Fields {{ host: {hat:#07x}, moves: &[{", ".join(f"({a}, {h}, {w})" for a, h, w in runs)}], lost: {lost:#010x} }}'
        else:
            val = {'Copy': 'Map::Copy', 'Drop': 'Map::Drop'}.get(kind) or f'Map::{kind}({arg:#07x})'
        c = f' // {name}{" SEEN" if s else ""}' + (f': {note}' if note and kind == 'Fields' else '')
        print(f'    ({at:#07x}, {val}),{c}')
    print('];')
    print(f'gen_regmap: {summary}; seen registers {len(seen)}, needing more than a copy {len(seen_need)}', file=sys.stderr)
    for l in seen_need:
        print('  ' + l, file=sys.stderr)
    unknown = sorted(a for a in seen if a not in g_at)
    if unknown:
        print(f'  seen but not in gfx103.json: {[hex(a) for a in unknown[:40]]}', file=sys.stderr)

main()
