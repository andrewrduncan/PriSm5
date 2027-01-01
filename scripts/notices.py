r"""Writes THIRD_PARTY_NOTICES.txt: the license notices of the third-party code compiled into
prism5.exe and prism5-os.exe (this project's own code: LICENSE).

    python -I scripts\notices.py
    python3 -I scripts/notices.py --target aarch64-apple-darwin --programs os,prism5 --out <file>

Without options: the Windows package's programs (prism5, os) for x86_64-pc-windows-msvc
into THIRD_PARTY_NOTICES.txt. The macOS and Linux packages (scripts/package-unix.sh) name their
own target and programs (PriSm5's crates; with it the fonts egui compiles in, and SDL3
where the package carries it) and write beside the package.

The crates are the ones linked into the two programs for the Windows target (`cargo metadata`
with Cargo.lock: normal dependencies, without proc-macros and build-time crates), each with the
license file it ships; where a crate offers a choice, MIT is used. Then the vendored C code
(LibAtrac9, minimp3, libopus, the mimalloc allocator libmimalloc-sys builds, the zstd library zstd-sys
builds), vgmstream's notice for the numbers of the HEVAG table, Mesa addrlib's notice for
the surface layout tables, the MIT notice of the earlier native port much of the runtime derives
from, the GPL projects the PS5 package reader (crates/ps5pkg, in every program through dsconfig)
was ported from, and the Rust standard library's notices (the toolchain's COPYRIGHT-library.html), each
distinct notice text once. The Microsoft C runtime linked statically needs no notice.
"""
import html
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'THIRD_PARTY_NOTICES.txt'
TARGET = 'x86_64-pc-windows-msvc'
PROGRAMS = ('prism5', 'os')
# The programs' shipped names in the notices' title.
SHIPPED = {'prism5': 'prism5', 'os': 'prism5-os'}
# The game's (third_party) C code and derived code are in these notices only with prism5.
EXTRA = []
# Where a crate offers several licenses, the first of these it offers is used.
PREFERENCE = ('MIT', 'ISC', 'Zlib', '0BSD', 'Apache-2.0', 'BSD-3-Clause', 'BSD-2-Clause', 'Unicode-3.0',
              'BSL-1.0', 'CDLA-Permissive-2.0')
EXT = r'(\.(md|txt))?'
LICENSE_FILES = {
    'MIT': [rf'licen[cs]e[-_.]?mit{EXT}', rf'mit[-_.]licen[cs]e{EXT}'],
    'ISC': [rf'licen[cs]e[-_.]?isc{EXT}'],
    'Zlib': [rf'licen[cs]e[-_.]?zlib{EXT}'],
    '0BSD': [rf'licen[cs]e[-_.]?0bsd{EXT}'],
    'Apache-2.0': [rf'licen[cs]e[-_.]?apache(-2\.0)?{EXT}'],
    'BSD-3-Clause': [rf'licen[cs]e[-_.]?bsd[-_.]?3[-_.]?clause{EXT}'],
    'BSD-2-Clause': [rf'licen[cs]e[-_.]?bsd[-_.]?2[-_.]?clause{EXT}'],
    'Unicode-3.0': [rf'licen[cs]e[-_.]?unicode{EXT}'],
    'BSL-1.0': [rf'licen[cs]e[-_.]?(bsl|boost)(-1\.0)?{EXT}'],
    # (webpki-roots: Mozilla's root certificates, data under the CDLA; its LICENSE.)
    'CDLA-Permissive-2.0': [],
}
# Crates whose license expression joins licenses that all apply: the expression decided on and
# the crate's files that carry them, all included (a new expression fails, to be decided again).
BY_HAND = {
    # (Its own code BSD-3-Clause; the zstd sources' legacy decoders BSD-2-Clause.)
    'zstd-sys': ('BSD-3-Clause AND BSD-2-Clause', ['LICENSE', 'LICENSE.BSD-2-Clause']),
    # (Its own code Apache-2.0; the libm code it carries MIT.)
    'dpi': ('Apache-2.0 AND MIT', ['LICENSE', 'LICENSE-LIBM-MIT']),
    # (MIT chosen for the code; the Unicode data tables Unicode-3.0.)
    'unicode-ident': ('(MIT OR Apache-2.0) AND Unicode-3.0', ['LICENSE-MIT', 'LICENSE-UNICODE']),
    'unicode-properties': ('(MIT OR Apache-2.0) AND Unicode-3.0', ['LICENSE-MIT', 'LICENSE-UNICODE']),
    # (The updater's TLS crypto: its own code ISC, code from BoringSSL Apache-2.0, a polyfill
    # from once_cell MIT; LICENSE says which is which.)
    'ring': ('Apache-2.0 AND ISC', ['LICENSE', 'LICENSE-other-bits', 'LICENSE-BoringSSL', 'src/polyfill/once_cell/LICENSE-MIT']),
    # (MIT chosen for the code, which ships no license file: '@MIT' is the standard text with
    # its authors; the fonts' own licenses are in the fonts section, egui_fonts_notice.)
    'epaint_default_fonts': ('(MIT OR Apache-2.0) AND OFL-1.1 AND Ubuntu-font-1.0', ['@MIT']),
}
# Accepted as well when the crate has a single license.
SINGLE_FILES = [rf'licen[cs]e{EXT}', rf'copying{EXT}']
NOTICE_FILE = rf'notice{EXT}'
# License texts of crates that ship none: iced's from its repository; rspirv and spirv are
# Apache-2.0 with no NOTICE file upstream, so the license text itself. openh264-sys2 keeps
# Cisco's OpenH264 license in upstream/LICENSE; the openh264 wrapper ships none (its README:
# BSD-2-Clause, Ralf Biedert).
UPSTREAM_TEXTS = {
    'iced-x86': ('MIT', 'third_party/licenses/iced-x86.txt'),
    'rspirv': ('Apache-2.0', 'third_party/licenses/Apache-2.0.txt'),
    'spirv': ('Apache-2.0', 'third_party/licenses/Apache-2.0.txt'),
    'openh264': ('BSD-2-Clause', 'third_party/licenses/openh264-rs.txt'),
    'openh264-sys2': ('BSD-2-Clause', 'third_party/licenses/openh264.txt'),
}
WIDTH = 78

MIT_TEXT = """\
Permission is hereby granted, free of charge, to any person obtaining a copy of this
software and associated documentation files (the "Software"), to deal in the Software
without restriction, including without limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons
to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
"""


# Crates that ship no license file (many egui, objc2 and accesskit crates: the license only in
# Cargo.toml): the license's standard text, an MIT one headed with the crate's authors as the
# copyright holders, and a note that says so.
STANDARD_TEXTS = {
    'MIT': None,
    'Apache-2.0': 'third_party/licenses/Apache-2.0.txt',
    'BSL-1.0': 'third_party/licenses/BSL-1.0.txt',
}


def standard_text(lic, p):
    note = f"(The crate ships no license file: the standard {lic} text"
    if lic != 'MIT':
        return note + '.)\n\n' + read(ROOT / STANDARD_TEXTS[lic])
    authors = ', '.join(re.sub(r'\s*<[^>]*>', '', a).strip() for a in p.get('authors') or []) \
        or f"the {p['name']} authors"
    return f"{note}, the copyright holders from its Cargo.toml authors.)\n\nCopyright (c) {authors}\n\n{MIT_TEXT}"


class Missing(Exception):
    """A crate's license text not found (`--lenient`: listed instead of failing)."""


# `--lenient` (development packages): crates whose license text is not found are listed in a
# section of their own instead of failing; a release is built without it.
LENIENT = False
MISSING = []


def fail(msg, crate=False):
    if crate and LENIENT:
        raise Missing(msg)
    sys.exit(f'notices.py: {msg}')


def read(path):
    text = path.read_text(encoding='utf-8').lstrip('﻿').replace('\r\n', '\n')
    return text.strip('\n') + '\n'


def metadata():
    return json.loads(subprocess.run(
        ['cargo', 'metadata', '--format-version', '1', '--locked', '--filter-platform', TARGET,
         '--manifest-path', str(ROOT / 'Cargo.toml')],
        capture_output=True, check=True).stdout)


def linked_crates(meta):
    pkgs = {p['id']: p for p in meta['packages']}
    nodes = {n['id']: n for n in meta['resolve']['nodes']}

    def proc_macro(p):
        return any('proc-macro' in t['kind'] for t in p['targets'])

    todo = [i for i, p in pkgs.items() if p['name'] in PROGRAMS and p['source'] is None]
    if len(todo) != len(PROGRAMS):
        fail('the programs are not in this workspace')
    seen = set()
    while todo:
        i = todo.pop()
        if i in seen:
            continue
        seen.add(i)
        for d in nodes[i]['deps']:
            if any(k['kind'] is None for k in d['dep_kinds']) and not proc_macro(pkgs[d['pkg']]):
                todo.append(d['pkg'])
    crates = [pkgs[i] for i in seen if pkgs[i]['source'] is not None]
    return sorted(crates, key=lambda p: (p['name'], p['version']))


def license_text(p):
    expr = (p.get('license') or '').strip()
    name = f"{p['name']} {p['version']}"
    if not expr:
        fail(f'{name}: no license field', True)
    if p['name'] in BY_HAND:
        decided, files = BY_HAND[p['name']]
        if expr != decided:
            fail(f"{name}: '{expr}' is not the expression decided on ('{decided}')", True)
        d = Path(p['manifest_path']).parent
        return expr, '\n'.join(standard_text('MIT', p) if f == '@MIT' else read(d / f) for f in files)
    # An AND joins licenses that all apply: decided by hand (BY_HAND). A WITH is never among
    # PREFERENCE, so an alternative with an exception is passed over for a plain one.
    if ' AND ' in expr:
        fail(f"{name}: '{expr}' needs a decision by hand", True)
    offered = [o.strip(' ()') for o in re.split(r'\s+OR\s+|/', expr)]
    lic = next((x for x in PREFERENCE if x in offered), None)
    if lic is None:
        fail(f"{name}: none of {PREFERENCE} in '{expr}'", True)
    d = Path(p['manifest_path']).parent
    files = sorted(f.name for f in d.iterdir() if f.is_file())
    patterns = LICENSE_FILES[lic] + (SINGLE_FILES if len(offered) == 1 else [])
    found = [f for f in files if any(re.fullmatch(x, f, re.I) for x in patterns)]
    if found:
        text = read(d / found[0])
    elif UPSTREAM_TEXTS.get(p['name'], (None,))[0] == lic:
        text = read(ROOT / UPSTREAM_TEXTS[p['name']][1])
    elif lic in STANDARD_TEXTS:
        text = standard_text(lic, p)
    else:
        fail(f'{name}: no {lic} license file among {files}', True)
    if lic == 'Apache-2.0':
        for f in files:
            if re.fullmatch(NOTICE_FILE, f, re.I):
                text += '\n' + read(d / f)
    return lic, text


def crates_section(crates):
    groups = {}
    for p in crates:
        try:
            lic, text = license_text(p)
        except Missing as e:
            MISSING.append((p, str(e)))
            continue
        groups.setdefault((lic, text), []).append(p)
    parts = []
    for (lic, text), members in groups.items():
        names = '\n'.join(f"{p['name']} {p['version']} ({p['license']})" for p in members)
        head = names + f'\nLicense used: {lic}'
        parts.append(f"{'-' * WIDTH}\n{head}\n{'-' * WIDTH}\n\n{text}")
    return '\n'.join(parts)


def mimalloc_notice(meta):
    """The mimalloc C library libmimalloc-sys builds into prism5.exe (its own MIT notice)."""
    p = next((p for p in meta['packages'] if p['name'] == 'libmimalloc-sys'), None)
    if p is None:
        fail('libmimalloc-sys not in the dependency graph')
    d = Path(p['manifest_path']).parent / 'c_src' / 'mimalloc'
    lic = next((f for f in [d / 'v2' / 'LICENSE', d / 'LICENSE'] if f.is_file()), None)
    if lic is None:
        fail(f'no mimalloc LICENSE under {d}')
    return read(lic)


def zstd_notice(meta):
    """The zstd C library zstd-sys builds into both programs (its own BSD notice)."""
    p = next((p for p in meta['packages'] if p['name'] == 'zstd-sys'), None)
    if p is None:
        fail('zstd-sys not in the dependency graph')
    lic = Path(p['manifest_path']).parent / 'zstd' / 'LICENSE'
    if not lic.is_file():
        fail(f'no zstd LICENSE at {lic}')
    return read(lic)


def rust_std_section():
    """The Rust standard library's notices from the toolchain that builds the programs (its
    COPYRIGHT-library.html): the in-tree entries, then each out-of-tree component once, then
    each distinct notice text once with the components that ship it. Only the components of
    the target's standard library (its sysroot's rlibs). Where a component offers MIT among its
    licenses, MIT is used and only its MIT notice is kept."""
    sysroot = Path(subprocess.run(['rustc', '--print', 'sysroot'], capture_output=True, check=True, text=True).stdout.strip())
    src = sysroot / 'share/doc/rust/COPYRIGHT-library.html'
    if not src.is_file():
        fail(f'missing {src}')
    doc = src.read_text(encoding='utf-8')
    libdir = sysroot / 'lib/rustlib' / TARGET / 'lib'
    linked = {re.sub(r'-[0-9a-f]+$', '', f.stem[3:]).replace('-', '_') for f in libdir.glob('lib*.rlib')}
    if not linked:
        fail(f'no rlibs in {libdir}')

    def plain(s):
        return re.sub(r'[^\x20-\x7e\n]', '', html.unescape(re.sub(r'<[^>]+>', '', s)))

    start = doc.find('id="in-tree-files"')
    split = doc.find('id="out-of-tree-dependencies"')
    if start < 0 or split < 0:
        fail(f'unexpected layout of {src}')
    in_tree = [l.strip() for l in plain(doc[doc.find('>', start) + 1:split]).splitlines() if l.strip()]
    in_tree = [l for l in in_tree if l != 'In-tree files' and not l.startswith('<h2')]
    comps, texts = [], {}
    for block in doc[split:].split('<h3>')[1:]:
        name = plain(block[:block.find('</h3>')]).strip()
        if name.rsplit('-', 1)[0].replace('-', '_') not in linked:
            continue

        def field(k):
            m = re.search(rf'<b>{k}:</b>(.*?)</p>', block, re.S)
            return ' '.join(plain(m.group(1)).split()) if m else ''

        lic = field('License') or '?'
        notices = [(plain(f), html.unescape(b).strip('\n') + '\n') for f, b in re.findall(r'<summary><code>(.*?)</code></summary>\s*<pre>(.*?)</pre>', block, re.S)]
        mit_option = re.search(r'\bMIT\b', lic) and re.search(r'\bOR\b|/', lic)
        if mit_option:
            notices = [n for n in notices if 'mit' in n[0].lower() or 'Permission is hereby granted' in n[1]]
        used = ' (MIT used)' if mit_option else ''
        comps.append(f'{name} - {lic}{used}')
        for fname, text in notices:
            key = ' '.join(text.split())
            texts.setdefault(key, [text, []])[1].append(f'{name} ({fname})')
    if not comps:
        fail(f'no components found in {src}')
    parts = [
        'The Rust standard library is dual-licensed under Apache-2.0 and MIT (MIT is',
        'used). Copyright the Rust Project Developers (https://thanks.rust-lang.org).',
        'Its in-tree files:',
        '',
        *in_tree,
        '',
        'The out-of-tree components it was built with:',
        '',
        *comps,
    ]
    for text, members in texts.values():
        parts.append('\n' + '-' * WIDTH + '\n' + '\n'.join(members) + '\n' + '-' * WIDTH + '\n\n' + text)
    return '\n'.join(parts)


INTRO = """\
Third-party notices: prism5.exe and prism5-os.exe
-------------------------------------------------

PriSm5, which runs PS5 games natively on PC and Mac, is free software under the GNU General Public
License, version 3 or (at your option) any later version (LICENSE). Besides its own code,
the two programs contain the third-party code below, used under the licenses shown, all of
which allow it in a program under the GPL version 3. Where a component offers a choice of
licenses, the one used is named.

This file is generated by scripts/notices.py from Cargo.lock and the components' own
license files.
"""


# The projects crates/ps5pkg (the PS5 package reader, linked into every program through dsconfig)
# is a port of. They are GPL, as PriSm5 is, so no other license text is needed; their copyright
# lines and sources are kept here as each ported module keeps them.
PS5PKG_NOTICE = """\
crates/ps5pkg reads PS5 game packages (.pkg). It is a Rust port of the reading side of the
package engine of Packwright (src/Packwright.Pkg), Copyright (c) 2026 itsmemac, GPL-3.0,
https://github.com/itsmemac/Packwright, a modified version of PS5 PKG Tool by pearlxcore,
GPL-3.0, https://github.com/pearlxcore/PS5PkgTool.

The engine builds on the format work and source of LibProsperoPKG ("LibProsperoPkg - A library
for building and inspecting PS5 packages. Copyright (C) 2026 SvenGDK"), GPL-3.0-or-later,
https://github.com/SvenGDK/LibProsperoPKG, which contains code derived from LibOrbisPkg by
maxton, GPL-3.0, https://github.com/maxton/LibOrbisPkg.

The Kraken decoder (crates/ps5pkg/src/kraken.rs) follows the "ooz" decoder by Powzix, GPL-3.0,
https://github.com/powzix/ooz, as LibProsperoPKG translated it.

These projects are licensed under the GNU General Public License, version 3 (LibProsperoPKG:
version 3 or any later version), the license of PriSm5 itself (LICENSE).
"""


def egui_fonts_notice(crates):
    """The fonts egui compiles into PriSm5 (epaint_default_fonts), each with its own
    license file from that crate: Ubuntu Light (Ubuntu Font Licence 1.0), Hack (its MIT-style
    license with the Bitstream Vera notice), Noto Emoji (SIL OFL 1.1), emoji-icon-font (MIT)."""
    p = next((p for p in crates if p['name'] == 'epaint_default_fonts'), None)
    if p is None:
        return None
    d = Path(p['manifest_path']).parent / 'fonts'
    parts = []
    for title, f in [('Ubuntu-Light.ttf', 'UFL.txt'), ('Hack-Regular.ttf', 'Hack-Regular.txt'), ('NotoEmoji-Regular.ttf, egui-icons.ttf', 'OFL.txt'), ('emoji-icon-font.ttf', 'emoji-icon-font-mit-license.txt')]:
        if not (d / f).is_file():
            fail(f'no {f} in {d}')
        parts.append(f"{'-' * WIDTH}\n{title}\n{'-' * WIDTH}\n\n{read(d / f)}")
    return '\n'.join(parts)


def sdl_notice(meta, sdl_license):
    """SDL3: built into the macOS game by sdl3-src, or the Linux package's libSDL3 (its source's
    LICENSE.txt given with --sdl-license)."""
    if sdl_license:
        return read(Path(sdl_license))
    p = next((p for p in meta['packages'] if p['name'] == 'sdl3-src'), None)
    if p is None:
        return None
    d = Path(p['manifest_path']).parent
    lic = next((f for f in d.rglob('LICENSE.txt') if f.parent.name.lower().startswith('sdl')), None)
    if lic is None:
        fail(f'no SDL LICENSE.txt under {d}')
    return read(lic)


def main():
    global TARGET, PROGRAMS, OUT
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', default=TARGET)
    ap.add_argument('--programs', default=','.join(PROGRAMS))
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--sdl-license', help='the LICENSE.txt of the SDL3 the package carries (Linux)')
    ap.add_argument('--lenient', action='store_true', help='list crates whose license text is not found instead of failing (development packages only)')
    a = ap.parse_args()
    global LENIENT
    LENIENT = a.lenient
    TARGET, PROGRAMS, OUT = a.target, tuple(a.programs.split(',')), Path(a.out)
    meta = metadata()
    crates = linked_crates(meta)
    names = [SHIPPED.get(p, p) for p in PROGRAMS]
    intro = INTRO
    if TARGET != 'x86_64-pc-windows-msvc':
        title = f"Third-party notices: {', '.join(names)} ({TARGET})"
        intro = title + '\n' + '-' * len(title) + INTRO[INTRO.index('\n', INTRO.index('\n') + 1):].replace('the two programs', 'the programs')
    sections = [('Rust crates', crates_section(crates))]
    fonts = egui_fonts_notice(crates)
    if fonts:
        sections.append(('The fonts compiled into the PriSm5 app (from epaint_default_fonts)', fonts))
    # (SDL3: the game's, and PriSm5's controllers.)
    sdl = sdl_notice(meta, a.sdl_license) if 'prism5' in PROGRAMS or a.sdl_license else None
    if sdl:
        sections.append(('SDL3: the window, input and sound of the game, and the controllers of the PriSm5 app', sdl))
    ps5pkg = ('PS5 package reading (crates/ps5pkg): the GPL projects it was ported from', PS5PKG_NOTICE)
    if 'prism5' not in PROGRAMS:
        sections += [('zstd (built by zstd-sys): the game read from and written to a .zar archive', zstd_notice(meta)),
                     ps5pkg,
                     ('The Rust standard library', rust_std_section())]
        write(intro, sections)
        return
    sections += [
        ('mimalloc (built by libmimalloc-sys): the memory allocator', mimalloc_notice(meta)),
        ('zstd (built by zstd-sys): the game read from and written to a .zar archive', zstd_notice(meta)),
        ('LibAtrac9 (third_party/libatrac9): ATRAC9 decoding', read(ROOT / 'third_party/libatrac9/LICENSE')),
        ('minimp3 (third_party/minimp3): MP3 decoding (CC0, no notice required)', read(ROOT / 'third_party/minimp3/LICENSE')),
        ('libopus (third_party/libopus): Opus decoding', read(ROOT / 'third_party/libopus/COPYING')),
        ('vgmstream: the numbers of the HEVAG predictor table (crates/runtime/src/hle/libs/ngs2_vag_table.rs; none of its code)',
         read(ROOT / 'third_party/licenses/vgmstream.txt')),
        ('Noto Sans, Noto Sans CJK, Noto Sans Arabic and Noto Sans Thai (third_party/noto-fonts): the fonts compiled in '
         'for the PS5 system fonts (libSceFont), under the SIL Open Font License 1.1',
         '\n\n'.join(f'{name}:\n\n' + read(ROOT / 'third_party/noto-fonts' / f'OFL-{name.replace(" ", "")}.txt')
                    for name in ['Noto Sans', 'Noto Sans CJK', 'Noto Sans Arabic', 'Noto Sans Thai'])),
        ('Mesa addrlib: the gfx10 surface layout tables and logic (crates/runtime/src/gpu/swizzle_tables.rs, tiling.rs)',
         'Copyright (C) 2007-2024 Advanced Micro Devices, Inc. All rights reserved.\n\n' + MIT_TEXT),
        ('The earlier native port much of crates/runtime, crates/sce-elf and crates/rdna derives from',
         'Copyright (c) 2026 SulphurS16 and the Bloodborne native port contributors\n\n' + MIT_TEXT),
        ps5pkg,
        ('The Rust standard library', rust_std_section()),
    ]
    write(intro, sections)


def write(intro, sections):
    if MISSING:
        lines = [f"{p['name']} {p['version']} ({p.get('license')}): {p.get('repository') or 'no repository named'}" for p, _ in MISSING]
        sections.append(('Development build: license texts still to be added for these crates (their licenses as declared)', '\n'.join(lines)))
        print(f'{len(MISSING)} crates without a license text found (listed in the notices):', file=sys.stderr)
        for _, why in MISSING:
            print('  ' + why, file=sys.stderr)
    out = [intro]
    for n, (title, body) in enumerate(sections, 1):
        out.append(f"\n{'-' * WIDTH}\n{n}. {title}\n{'-' * WIDTH}\n\n{body}")
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:  # (Path.write_text's newline= needs 3.10; macOS has 3.9)
        f.write(''.join(out))
    print(f'{OUT.name}: {OUT.stat().st_size} bytes')


if __name__ == '__main__':
    main()
