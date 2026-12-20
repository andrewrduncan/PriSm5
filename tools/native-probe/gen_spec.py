#!/usr/bin/env python3
"""E2: build a dispatch spec (JSON) for `native-probe e2` from a frame capture.

gen_spec.py <capture.txt> <shader addr hex> <guest .bin> <host .enc (llvm-mc -show-encoding)> <host vgprs> <out.json> [dispatch #]

The capture has the dispatch's registers, user data and V# summaries (address in the table,
base, stride, records, format, dst_sel, oob) but no memory. The spec rebuilds the V#s (guest
gfx10 words for rdna::emu, host gfx11 words for the GPU), gives every table a 64 KiB region of
seeded random data around them and every buffer its range of seeded random data.
"""
import json, re, sys

def words_of_enc(path):
    b = bytearray()
    for line in open(path):
        m = re.search(r'; encoding: \[(.*)\]', line)
        if m:
            b += bytes(int(x, 16) for x in m.group(1).split(','))
    return b

def guest_code(path):
    b = open(path, 'rb').read()
    i = b.find(b'sl00')
    return b[:i] if i > 0 else b

def vsharp(base, stride, records, fmt, dst_sel, oob, host):
    w0 = base & 0xffffffff
    w1 = ((base >> 32) & 0xffff) | ((stride & 0x3fff) << 16)
    w2 = records & 0xffffffff
    if host == 'gfx10':
        w3 = dst_sel | ((fmt & 0x7f) << 12) | (1 << 24) | ((oob & 3) << 28)
    else:  # gfx11: FORMAT [17:12], no RESOURCE_LEVEL; formats used here keep their numbers
        assert fmt in (5, 20, 0), 'format %d needs the gfx10->gfx11 table' % fmt
        w3 = dst_sel | ((fmt & 0x3f) << 12) | ((oob & 3) << 28)
    return [w0, w1, w2, w3]

def main():
    cap, addr, gbin, henc, hvgprs, out = sys.argv[1:7]
    nth = int(sys.argv[7]) if len(sys.argv) > 7 else 0
    addr = int(addr, 16)
    lines = open(cap).read().split('\n')
    hits = [i for i, l in enumerate(lines) if re.match(r'\s+cs 0x%x ' % addr, l)]
    i = hits[nth]
    d = re.search(r'(\d+)x(\d+)x(\d+) initiator (\S+) threads (\d+)x(\d+)x(\d+)', lines[i - 2])
    groups = [int(d.group(k)) for k in (1, 2, 3)]
    initiator = int(d.group(4), 16)
    threads = [int(d.group(k)) for k in (5, 6, 7)]
    m = re.match(r'\s+cs \S+ rsrc1 (\S+) rsrc2 (\S+) user\[(\d+)\] (.*)', lines[i])
    rsrc1, rsrc2 = int(m.group(1), 16), int(m.group(2), 16)
    user = [int(x, 16) for x in m.group(4).split()][: int(m.group(3))]
    vs = []
    j = i + 1
    while j < len(lines) and re.match(r'\s+\d+: ', lines[j]):
        v = re.match(r'\s+\d+: V# (\S+) stride (\d+) records (\d+) format (\d+) dst_sel (\S+) oob (\d+) (\S+)(?: @(\S+))?', lines[j])
        if not v:
            raise SystemExit('not a V#: ' + lines[j])
        vs.append(dict(base=int(v.group(1), 16), stride=int(v.group(2)), records=int(v.group(3)), fmt=int(v.group(4)),
                       dst_sel=int(v.group(5), 16), oob=int(v.group(6)), use=v.group(7), at=int(v.group(8), 16) if v.group(8) else None))
        j += 1
    ranges = []  # (lo, hi, kind)
    PAGE = 4096
    # tables: 64 KiB around each user-data pointer that holds a table (pairs of user SGPRs)
    for k in range(0, len(user) - 1, 2):
        p = user[k] | (user[k + 1] << 32)
        if 0x1_0000_0000 <= p < 0x8000_0000_0000:
            ranges.append((p & ~(PAGE - 1), (p & ~(PAGE - 1)) + 0x10000, 'table'))
    patches = []
    for v in vs:
        if v['at'] is not None:
            ranges.append((v['at'] & ~(PAGE - 1), ((v['at'] + 16 + PAGE - 1) & ~(PAGE - 1)), 'table'))
            patches.append(dict(va=v['at'], guest=vsharp(v['base'], v['stride'], v['records'], v['fmt'], v['dst_sel'], v['oob'], 'gfx10'),
                                host=vsharp(v['base'], v['stride'], v['records'], v['fmt'], v['dst_sel'], v['oob'], 'gfx11')))
        if v['base']:
            size = v['records'] * (v['stride'] if v['stride'] else 1)
            ranges.append((v['base'] & ~(PAGE - 1), (v['base'] + size + PAGE - 1) & ~(PAGE - 1), 'data'))
    hc = open(henc, 'rb').read() if henc.endswith('.bin') else words_of_enc(henc)
    gc = guest_code(gbin)
    ranges.append((addr & ~(PAGE - 1), (addr + max(len(hc), len(gc)) + PAGE - 1) & ~(PAGE - 1), 'code'))
    # merge overlapping / adjacent ranges (code kept apart: it is mapped executable)
    ranges.sort()
    merged = []
    for lo, hi, k in ranges:
        if merged and lo <= merged[-1][1] and (k == 'code') == (merged[-1][2] == 'code'):
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi, k])
    spec = dict(
        code_va=addr, host_code=hc.hex(), guest_code=gc.hex(), rsrc1=rsrc1, rsrc2=rsrc2, host_vgprs=int(hvgprs),
        user=user, groups=groups, threads=threads, initiator=initiator,
        regions=[dict(va=lo, size=hi - lo, kind=k) for lo, hi, k in merged], patches=patches,
    )
    json.dump(spec, open(out, 'w'), indent=1)
    print('groups %s threads %s user %s' % (groups, threads, ' '.join('%08x' % u for u in user)))
    for r in spec['regions']:
        print('region %#x +%#x %s' % (r['va'], r['size'], r['kind']))
    for p in patches:
        print('V# @%#x guest %s host %s' % (p['va'], ' '.join('%08x' % w for w in p['guest']), ' '.join('%08x' % w for w in p['host'])))

if __name__ == '__main__':
    main()
