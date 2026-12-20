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

# gfx10 -> gfx11 FORMAT numbers, matched by name (Mesa src/amd/registers gfx10-rsrc.json / gfx11-rsrc.json)
GFX10_TO_GFX11_FORMAT = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18, 19: 19, 20: 20, 21: 21, 22: 22, 23: 23, 24: 24, 25: 25, 26: 26, 27: 27, 28: 28, 29: 29, 36: 30, 43: 31, 44: 32, 45: 33, 48: 34, 49: 35, 50: 36, 51: 37, 52: 38, 53: 39, 54: 40, 55: 41, 56: 42, 57: 43, 58: 44, 59: 45, 60: 46, 61: 47, 62: 48, 63: 49, 64: 50, 65: 51, 66: 52, 67: 53, 68: 54, 69: 55, 70: 56, 71: 57, 72: 58, 73: 59, 74: 60, 75: 61, 76: 62, 77: 63, 128: 64, 129: 65, 130: 66, 131: 227, 132: 67, 133: 68, 134: 69, 135: 70, 136: 71, 137: 72, 138: 73, 139: 74, 140: 75, 141: 76, 142: 77, 143: 78, 144: 79, 145: 80, 146: 81, 147: 82, 148: 83, 149: 84, 150: 85, 151: 86, 152: 87, 153: 88, 154: 89, 169: 109, 170: 110, 171: 111, 172: 112, 173: 113, 174: 114, 175: 115, 176: 116, 177: 117, 178: 118, 179: 119, 180: 120, 181: 121, 182: 122, 265: 207, 266: 208, 267: 209, 268: 210, 269: 211, 270: 212, 271: 213, 272: 214, 273: 215, 274: 216, 275: 217, 276: 218, 277: 219, 278: 220, 279: 90, 280: 91, 281: 92, 282: 93, 283: 94, 284: 95, 285: 228, 286: 205, 292: 206}

# gfx10 FORMAT -> its name (bits per element from the name: 8_8_8_8_UNORM -> 32)
GFX10_FORMAT_NAME = {0: 'INVALID', 1: '8_UNORM', 2: '8_SNORM', 3: '8_USCALED', 4: '8_SSCALED', 5: '8_UINT', 6: '8_SINT', 7: '16_UNORM', 8: '16_SNORM', 9: '16_USCALED', 10: '16_SSCALED', 11: '16_UINT', 12: '16_SINT', 13: '16_FLOAT', 14: '8_8_UNORM', 15: '8_8_SNORM', 16: '8_8_USCALED', 17: '8_8_SSCALED', 18: '8_8_UINT', 19: '8_8_SINT', 20: '32_UINT', 21: '32_SINT', 22: '32_FLOAT', 23: '16_16_UNORM', 24: '16_16_SNORM', 25: '16_16_USCALED', 26: '16_16_SSCALED', 27: '16_16_UINT', 28: '16_16_SINT', 29: '16_16_FLOAT', 30: '10_11_11_UNORM', 31: '10_11_11_SNORM', 32: '10_11_11_USCALED', 33: '10_11_11_SSCALED', 34: '10_11_11_UINT', 35: '10_11_11_SINT', 36: '10_11_11_FLOAT', 37: '11_11_10_UNORM', 38: '11_11_10_SNORM', 39: '11_11_10_USCALED', 40: '11_11_10_SSCALED', 41: '11_11_10_UINT', 42: '11_11_10_SINT', 43: '11_11_10_FLOAT', 44: '10_10_10_2_UNORM', 45: '10_10_10_2_SNORM', 46: '10_10_10_2_USCALED', 47: '10_10_10_2_SSCALED', 48: '10_10_10_2_UINT', 49: '10_10_10_2_SINT', 50: '2_10_10_10_UNORM', 51: '2_10_10_10_SNORM', 52: '2_10_10_10_USCALED', 53: '2_10_10_10_SSCALED', 54: '2_10_10_10_UINT', 55: '2_10_10_10_SINT', 56: '8_8_8_8_UNORM', 57: '8_8_8_8_SNORM', 58: '8_8_8_8_USCALED', 59: '8_8_8_8_SSCALED', 60: '8_8_8_8_UINT', 61: '8_8_8_8_SINT', 62: '32_32_UINT', 63: '32_32_SINT', 64: '32_32_FLOAT', 65: '16_16_16_16_UNORM', 66: '16_16_16_16_SNORM', 67: '16_16_16_16_USCALED', 68: '16_16_16_16_SSCALED', 69: '16_16_16_16_UINT', 70: '16_16_16_16_SINT', 71: '16_16_16_16_FLOAT', 72: '32_32_32_UINT', 73: '32_32_32_SINT', 74: '32_32_32_FLOAT', 75: '32_32_32_32_UINT', 76: '32_32_32_32_SINT', 77: '32_32_32_32_FLOAT', 128: '8_SRGB', 129: '8_8_SRGB', 130: '8_8_8_8_SRGB', 131: '6E4_FLOAT', 132: '5_9_9_9_FLOAT', 133: '5_6_5_UNORM', 134: '1_5_5_5_UNORM', 135: '5_5_5_1_UNORM', 136: '4_4_4_4_UNORM', 137: '4_4_UNORM', 138: '1_UNORM', 139: '1_REVERSED_UNORM', 140: '32_FLOAT_CLAMP', 141: '8_24_UNORM', 142: '8_24_UINT', 143: '24_8_UNORM', 144: '24_8_UINT', 145: 'X24_8_32_UINT', 146: 'X24_8_32_FLOAT', 147: 'GB_GR_UNORM', 148: 'GB_GR_SNORM', 149: 'GB_GR_UINT', 150: 'GB_GR_SRGB', 151: 'BG_RG_UNORM', 152: 'BG_RG_SNORM', 153: 'BG_RG_UINT', 154: 'BG_RG_SRGB', 156: 'FMASK8_S2_F1', 157: 'FMASK8_S4_F1', 158: 'FMASK8_S8_F1', 159: 'FMASK8_S2_F2', 160: 'FMASK8_S4_F2', 161: 'FMASK8_S4_F4', 162: 'FMASK16_S16_F1', 163: 'FMASK16_S8_F2', 164: 'FMASK32_S16_F2', 165: 'FMASK32_S8_F4', 166: 'FMASK32_S8_F8', 167: 'FMASK64_S16_F4', 168: 'FMASK64_S16_F8', 169: 'BC1_UNORM', 170: 'BC1_SRGB', 171: 'BC2_UNORM', 172: 'BC2_SRGB', 173: 'BC3_UNORM', 174: 'BC3_SRGB', 175: 'BC4_UNORM', 176: 'BC4_SNORM', 177: 'BC5_UNORM', 178: 'BC5_SNORM', 179: 'BC6_UFLOAT', 180: 'BC6_SFLOAT', 181: 'BC7_UNORM', 182: 'BC7_SRGB', 265: 'MM_8_UNORM', 266: 'MM_8_UINT', 267: 'MM_8_8_UNORM', 268: 'MM_8_8_UINT', 269: 'MM_8_8_8_8_UNORM', 270: 'MM_8_8_8_8_UINT', 271: 'MM_VYUY8_UNORM', 272: 'MM_VYUY8_UINT', 273: 'MM_10_11_11_UNORM', 274: 'MM_10_11_11_UINT', 275: 'MM_2_10_10_10_UNORM', 276: 'MM_2_10_10_10_UINT', 277: 'MM_16_16_16_16_UNORM', 278: 'MM_16_16_16_16_UINT', 279: 'MM_10_IN_16_UNORM', 280: 'MM_10_IN_16_UINT', 281: 'MM_10_IN_16_16_UNORM', 282: 'MM_10_IN_16_16_UINT', 283: 'MM_10_IN_16_16_16_16_UNORM ', 284: 'MM_10_IN_16_16_16_16_UINT', 285: '7E3_FLOAT', 286: 'YCBCR_UNORM', 287: 'YCBCR_SNORM', 288: 'YCBCR_USCALED', 289: 'YCBCR_SSCALED', 290: 'YCBCR_UINT', 291: 'YCBCR_SINT', 292: 'YCBCR_SRGB'}

def fmt_bytes(fmt):
    name = GFX10_FORMAT_NAME[fmt]
    bits = sum(int(x) for x in re.findall(r'\d+', name.split('_UNORM')[0].split('_SNORM')[0].split('_UINT')[0].split('_SINT')[0].split('_FLOAT')[0].split('_SRGB')[0].split('_USCALED')[0].split('_SSCALED')[0]))
    return max(1, bits // 8)

def bits_get(w, lo, n):
    return (w >> lo) & ((1 << n) - 1)

def bits_set(w, lo, n, v):
    m = ((1 << n) - 1) << lo
    return (w & ~m) | ((v << lo) & m)

def tsharp_guest(w, tiled):
    """the guest T# as the test gives it: uncompressed (DCC off), linear unless tiled"""
    w = list(w)
    if not tiled:
        w[3] = bits_set(w[3], 20, 5, 0)        # SW_MODE linear
    w[6] = bits_set(w[6], 20, 2, 0)            # WRITE_COMPRESS_ENABLE, COMPRESSION_EN
    return w

def tsharp_gfx11(g):
    """gfx10 T# words -> gfx11 (Mesa src/amd/registers gfx10-rsrc.json / gfx11-rsrc.json)"""
    w = list(g)
    fmt10 = bits_get(g[1], 20, 9)
    assert fmt10 in GFX10_TO_GFX11_FORMAT, 'gfx10 image format %d has no gfx11 equal' % fmt10
    min_lod = bits_get(g[1], 8, 12)
    max_mip = bits_get(g[5], 4, 4)
    big_page = bits_get(g[5], 31, 1)
    llc = bits_get(g[6], 8, 2)
    w[1] = (g[1] & 0xff) | (llc << 13) | (big_page << 15) | (max_mip << 16) | (GFX10_TO_GFX11_FORMAT[fmt10] << 20) | (g[1] & 0xc0000000)
    w[2] = g[2] & 0x7fffffff                   # no RESOURCE_LEVEL
    w[5] = (g[5] & 0x05ffff0f) | ((min_lod & 0x1f) << 27)
    w[5] &= ~(1 << 25)                         # LOD_HDW_CNT_EN gone
    w[6] = (g[6] & ~0x3ff) | (min_lod >> 5)    # MIN_LOD_HI over COUNTER_BANK_ID / LLC_NOALLOC
    return w

def vsharp(base, stride, records, fmt, dst_sel, oob, host):
    w0 = base & 0xffffffff
    w1 = ((base >> 32) & 0xffff) | ((stride & 0x3fff) << 16)
    w2 = records & 0xffffffff
    if host == 'gfx10':
        w3 = dst_sel | ((fmt & 0x7f) << 12) | (1 << 24) | ((oob & 3) << 28)
    else:  # gfx11: FORMAT [17:12] (renumbered), no RESOURCE_LEVEL
        assert fmt == 0 or fmt in GFX10_TO_GFX11_FORMAT, 'gfx10 format %d has no gfx11 equal' % fmt
        w3 = dst_sel | ((GFX10_TO_GFX11_FORMAT.get(fmt, 0) & 0x3f) << 12) | ((oob & 3) << 28)
    return [w0, w1, w2, w3]

def main():
    cap, addr, gbin, henc, hvgprs, out = sys.argv[1:7]
    nth = int(sys.argv[7]) if len(sys.argv) > 7 else 0
    # extra setup the capture has no memory for:
    #   ptr[N]:<byte offset>=<va>       pointer in user SGPR pair N (default 0) to a mapped 64 KiB block
    #   set:<va>=<w0>,<w1>,...         dwords written at <va> (guest and host alike)
    extra = sys.argv[8:]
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
    ts = []
    while j < len(lines) and re.match(r'\s+\d+: ', lines[j]):
        t = re.match(r'\s+\d+: T# (\S+) format (\d+) (\d+)x(\d+)x(\d+) type (\d+) sw_mode (\d+) levels (\d+)\.\.(\d+) .* (\S+) @(\S+) \[(.*)\]', lines[j])
        if t:
            ts.append(dict(base=int(t.group(1), 16), fmt=int(t.group(2)), w=int(t.group(3)), h=int(t.group(4)), d=int(t.group(5)),
                           last=int(t.group(9)), at=int(t.group(11), 16), words=[int(x, 16) for x in t.group(12).split()]))
            j += 1
            continue
        if re.match(r'\s+\d+: S# ', lines[j]):
            j += 1   # samplers: built in SGPRs by the program (gfx10 S# words valid on gfx11 as they are)
            continue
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
    for x in extra:
        kind, _, rest = x.partition(':')
        lhs, _, rhs = rest.partition('=')
        if re.fullmatch(r'ptr\d*', kind):
            sgpr = int(kind[3:] or '0')
            if sgpr + 1 >= len(user):
                raise SystemExit('pointer table SGPR pair outside user data: ' + kind)
            table = user[sgpr] | (user[sgpr + 1] << 32)
            at, va = table + int(lhs, 16), int(rhs, 16)
            ranges.append((at & ~(PAGE - 1), (at + 8 + PAGE - 1) & ~(PAGE - 1), 'table'))
            ranges.append((va & ~(PAGE - 1), (va & ~(PAGE - 1)) + 0x10000, 'data'))
            patches.append(dict(va=at, guest=[va & 0xffffffff, va >> 32], host=[va & 0xffffffff, va >> 32]))
        elif kind == 'set':
            ws = [int(w, 0) for w in rhs.split(',')]
            patches.append(dict(va=int(lhs, 16), guest=ws, host=ws))
        elif x == 'tiled':
            pass
        else:
            raise SystemExit('unknown extra ' + x)
    tiled = 'tiled' in extra
    for t in ts:
        g = tsharp_guest(t['words'], tiled)
        patches.append(dict(va=t['at'], guest=g, host=tsharp_gfx11(g)))
        ranges.append((t['at'] & ~(PAGE - 1), ((t['at'] + 32 + PAGE - 1) & ~(PAGE - 1)), 'table'))
        # the image: mip 0 (pitch = width: the widths here are 256-byte multiples) and its mips, x1.5
        bpe = fmt_bytes(t['fmt'])
        pitch = (t['w'] * bpe + 255) & ~255     # linear: 256-byte pitch alignment (gfx10 and gfx11)
        size = pitch * t['h'] * t['d']
        size = (size * 3 // 2 if t['last'] > 0 else size) + 0x10000   # mips, and a margin
        base = t['base']
        ranges.append((base & ~0xffff, (base + size + 0xffff) & ~0xffff, 'data'))
    hc = open(henc, 'rb').read() if henc.endswith('.bin') else words_of_enc(henc)
    gc = guest_code(gbin)
    # + 8 KiB: the instruction prefetcher reads past s_endpgm (a fault there hangs the queue; RADV pads code too)
    ranges.append((addr & ~(PAGE - 1), (addr + max(len(hc), len(gc)) + 0x2000 + PAGE - 1) & ~(PAGE - 1), 'code'))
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
        print('patch @%#x guest %s host %s' % (p['va'], ' '.join('%08x' % w for w in p['guest']), ' '.join('%08x' % w for w in p['host'])))

if __name__ == '__main__':
    main()
