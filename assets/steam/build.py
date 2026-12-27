#!/usr/bin/env python3
"""Renders the PriSm5 Steam asset pack. Needs rsvg-convert (librsvg) and Pillow.

    python3 assets/steam/build.py [name-filter]
"""
import math, random, subprocess, sys, io
from pathlib import Path
from PIL import Image, ImageChops

OUT = Path(__file__).resolve().parent
BLUE, AMBER, WHITE = "#1f9bff", "#ffb71c", "#e6e8f4"
H3 = math.sqrt(3) / 2

# "PriSm5" traced as strokes, in a 1809 x 412 box, stroke 67.
WM_W, WM_H = 1809, 412
WORD = ('<g transform="translate(-54.5 -59)" fill="none" stroke-width="67" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M88 437V93H205A101 101 0 0 1 205 295H88M421 437V205M421 312A107 107 0 0 1 528 205H542'
        'M648 205V437M648 93h.01M992 93H850A86.5 86.5 0 0 0 850 266H907A85.5 85.5 0 0 1 907 437H765'
        'M1113 437V205M1113 300A95 95 0 0 1 1303 300V437M1303 300A95 95 0 0 1 1493 300V437'
        'M1820 93H1631V242H1732A97.5 97.5 0 0 1 1732 437H1610"/></g>')


class Art:
    def __init__(s, w, h, seed=5):
        s.w, s.h, s.defs, s.body, s.n = w, h, [], [], 0
        s.rng = random.Random(seed)

    def uid(s):
        s.n += 1
        return f"i{s.n}"

    def add(s, x):
        s.body.append(x)

    def lin(s, p, q, stops):
        i = s.uid()
        st = "".join(f'<stop offset="{o}" stop-color="{c}" stop-opacity="{a}"/>' for o, c, a in stops)
        s.defs.append(f'<linearGradient id="{i}" gradientUnits="userSpaceOnUse" x1="{p[0]}" y1="{p[1]}" x2="{q[0]}" y2="{q[1]}">{st}</linearGradient>')
        return f"url(#{i})"

    def blur(s, r):
        i = s.uid()
        s.defs.append(f'<filter id="{i}" filterUnits="userSpaceOnUse" x="{-s.w}" y="{-s.h}" width="{3*s.w}" height="{3*s.h}"><feGaussianBlur stdDeviation="{r}"/></filter>')
        return f"url(#{i})"

    def blob(s, x, y, rx, ry, c, a):
        i = s.uid()
        s.defs.append(f'<radialGradient id="{i}"><stop offset="0" stop-color="{c}" stop-opacity="{a}"/><stop offset=".5" stop-color="{c}" stop-opacity="{a*.38}"/><stop offset="1" stop-color="{c}" stop-opacity="0"/></radialGradient>')
        s.add(f'<ellipse cx="{x}" cy="{y}" rx="{rx}" ry="{ry}" fill="url(#{i})"/>')

    def bg(s, top="#1d1650", bot="#080618"):
        g = s.lin((0, 0), (s.w * .25, s.h), [(0, top, 1), (.55, "#120d38", 1), (1, bot, 1)])
        s.add(f'<rect width="{s.w}" height="{s.h}" fill="{g}"/>')

    def dust(s, n, box, r, c="#cfc6ff", a=.5):
        x0, y0, x1, y1 = box
        for _ in range(n):
            x, y = s.rng.uniform(x0, x1), s.rng.uniform(y0, y1)
            s.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r*s.rng.uniform(.3,1):.2f}" fill="{c}" opacity="{a*s.rng.uniform(.2,1):.2f}"/>')

    def rings(s, cx, cy, size, scales, a=.2, sw=1.5):
        """Echo outlines sharing the prism's centroid."""
        for k in scales:
            t = size * k
            g = cy + size * H3 * 2 / 3
            top = g - t * H3 * 2 / 3
            s.add(f'<path d="M{cx} {top}L{cx+t/2} {top+t*H3}H{cx-t/2}Z" fill="none" stroke="#a9b4ff" stroke-width="{sw}" opacity="{a/k**1.1:.3f}"/>')

    def ribbon(s, p0, c0, c1, p1, w0, w1, col, a=1, fade=.45, glow=None):
        def nrm(a_, b_):
            dx, dy = b_[0] - a_[0], b_[1] - a_[1]
            d = math.hypot(dx, dy) or 1
            return -dy / d, dx / d
        n0, n1 = nrm(p0, c0), nrm(c1, p1)
        wm = w0 + (w1 - w0) * .22

        def edge(t):
            o = lambda p, n, w: (p[0] + n[0] * t * w / 2, p[1] + n[1] * t * w / 2)
            return [o(p0, n0, w0), o(c0, n0, wm), o(c1, n1, w1), o(p1, n1, w1)]
        f = lambda p: f"{p[0]:.1f} {p[1]:.1f}"
        band = lambda u, v: (f"M{f(u[0])}C{f(u[1])} {f(u[2])} {f(u[3])}L{f(v[3])}C{f(v[2])} {f(v[1])} {f(v[0])}Z")
        shape = band(edge(-1), edge(1))
        fill = s.lin(p0, p1, [(0, "#ffffff", a), (.1, col, a), (.55, col, a * .86), (1, col, a * fade)])
        glow = glow or w1 * .35
        s.add(f'<path d="{shape}" fill="{col}" opacity="{.42*a}" filter="{s.blur(glow)}"/>')
        s.add(f'<path d="{shape}" fill="{fill}"/>')
        # Light fibres inside the band: darker lower half, bright filaments.
        shade = s.lin(p0, p1, [(0, "#0a0730", 0), (.35, "#0a0730", .12), (1, "#0a0730", .24)])
        s.add(f'<path d="{band(edge(.15), edge(1))}" fill="{shade}"/>')
        for _ in range(9):
            t = s.rng.uniform(-.92, .8)
            th = s.rng.uniform(.012, .07)
            hi = s.lin(p0, p1, [(0, "#ffffff", 0), (.25, "#ffffff", .42 * a), (1, "#ffffff", .03)])
            s.add(f'<path d="{band(edge(t), edge(t+th))}" fill="{hi}"/>')

    def beam_in(s, p0, p1, w0, w1, a=1):
        """Violet source light narrowing into the prism."""
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        d = math.hypot(dx, dy)
        n = (-dy / d, dx / d)
        q = lambda p, w, k: (p[0] + n[0] * w / 2 * k, p[1] + n[1] * w / 2 * k)
        poly = lambda k: "M%.1f %.1fL%.1f %.1fL%.1f %.1fL%.1f %.1fZ" % (*q(p0, w0, k), *q(p1, w1, k), *q(p1, w1, -k), *q(p0, w0, -k))
        g = s.lin(p0, p1, [(0, "#6a3df0", .55 * a), (.6, "#8b5cff", .95 * a), (1, "#e6dcff", a)])
        s.add(f'<path d="{poly(1.3)}" fill="#7c4dff" opacity="{.6*a}" filter="{s.blur(w0*.3)}"/>')
        s.add(f'<path d="{poly(1)}" fill="{g}"/>')
        s.add(f'<path d="{poly(.35)}" fill="#cdbbff" opacity="{.4*a}"/>')

    def face(s, cx, cy, size, f, side):
        return cx + side * f * size / 2, cy + f * size * H3

    def prism(s, cx, cy, size, sw=.075, ray=None, glow=1, fill=True):
        """cx, cy is the apex of the stroke's centreline."""
        h, w = size * H3, size * sw
        tri = f"M{cx} {cy}L{cx+size/2} {cy+h}H{cx-size/2}Z"
        if fill:
            g = s.lin((cx - size * .2, cy), (cx + size * .3, cy + h), [(0, "#1d4a86", 1), (.5, "#1f2a72", 1), (1, "#4a2f98", 1)])
            s.add(f'<path d="{tri}" fill="{g}"/>')
            # Glass facets.
            k = cy + h * .66
            for pts, c, a in ((f"M{cx} {cy}L{cx} {k}L{cx-size/2} {cy+h}Z", "#6fd6ff", .10),
                              (f"M{cx-size/2} {cy+h}L{cx} {k}L{cx+size/2} {cy+h}Z", "#b58bff", .15)):
                s.add(f'<path d="{pts}" fill="{c}" opacity="{a}"/>')
        if ray:
            a, b = ray
            s.add(f'<path d="M{a[0]} {a[1]}L{b[0]} {b[1]}" stroke="#bfe6ff" stroke-width="{w*.9}" opacity=".85" filter="{s.blur(w*.42)}"/>')
            s.add(f'<path d="M{a[0]} {a[1]}L{b[0]} {b[1]}" stroke="#fff" stroke-width="{w*.36}"/>')
        if glow:
            s.add(f'<path d="{tri}" fill="none" stroke="#2ee6b6" stroke-width="{w*1.3}" stroke-linejoin="round" opacity="{.55*glow}" filter="{s.blur(w*1.25)}"/>')
        g = s.lin((cx - size * .3, cy), (cx + size * .4, cy + h), [(0, "#86fbdc", 1), (.45, "#4eeac2", 1), (1, "#1ccba2", 1)])
        s.add(f'<path d="{tri}" fill="none" stroke="{g}" stroke-width="{w}" stroke-linejoin="round"/>')
        hl = s.lin((cx - size / 2, cy + h), (cx, cy), [(0, "#ffffff", .1), (1, "#ffffff", .75)])
        s.add(f'<path d="M{cx-size/2} {cy+h}L{cx} {cy}" stroke="{hl}" stroke-width="{w*.12}" stroke-linecap="round" transform="translate({-w*.26} {-w*.15})"/>')

    def word(s, x, y, w, glow=.55, shadow=True):
        k = w / WM_W
        t = f'<g transform="translate({x} {y}) scale({k})"'
        if shadow:
            s.add(f'<g filter="{s.blur(w*.022)}" opacity=".75">{t} stroke="#070417">{WORD}</g></g>')
        if glow:
            s.add(f'<g filter="{s.blur(w*.03)}" opacity="{glow}">{t} stroke="#6f7dff">{WORD}</g></g>')
        s.add(f'{t} stroke="#fff">{WORD}</g>')

    def glyph(s, kind, x, y, r, rot=0, a=1, soft=0):
        d = {"x": f"M{-r} {-r}L{r} {r}M{r} {-r}L{-r} {r}",
             "o": f"M{-r} 0A{r} {r} 0 1 1 {r} 0A{r} {r} 0 1 1 {-r} 0Z",
             "s": f"M{-r} {-r}H{r}V{r}H{-r}Z",
             "t": f"M0 {-r*1.1}L{r*1.1} {r*.8}H{-r*1.1}Z"}[kind]
        i = s.uid()
        s.defs.append(f'<linearGradient id="{i}" gradientUnits="userSpaceOnUse" x1="{-r}" y1="{-r}" x2="{r}" y2="{r}"><stop offset="0" stop-color="#cbb6ff"/><stop offset="1" stop-color="#7a4bf0"/></linearGradient>')
        p = f'<path d="{d}" fill="none" stroke="url(#{i})" stroke-width="{r*.3}" stroke-linecap="round" stroke-linejoin="round" transform="translate({x} {y}) rotate({rot})"/>'
        s.add(f'<g opacity="{a}"' + (f' filter="{s.blur(soft)}"' if soft else "") + f">{p}</g>")

    def fade(s, y0, y1, c="#080618", a=.95):
        s.add(f'<rect y="{min(y0,y1)}" width="{s.w}" height="{max(abs(y1-y0), 1)}" fill="{s.lin((0,y0),(0,y1),[(0,c,0),(1,c,a)])}"/>')

    def svg(s):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{s.w}" height="{s.h}" viewBox="0 0 {s.w} {s.h}">'
                f'<defs>{"".join(s.defs)}</defs>{"".join(s.body)}</svg>')

    def render(s, grain=5):
        png = subprocess.run(["rsvg-convert", "--unlimited"], input=s.svg().encode(), stdout=subprocess.PIPE, check=True).stdout
        im = Image.open(io.BytesIO(png)).convert("RGBA")
        if not grain:
            return im
        rgb = im.convert("RGB")
        noise = Image.merge("RGB", [Image.effect_noise(im.size, grain)] * 3)
        return ImageChops.add(rgb, noise, 1, -128)   # breaks up gradient banding


def optics(a, cx, cy, size, src, dests, w_in, w0, fi=.56, fo=.52, bend=.5, ribbon_a=1, fade=.45, **kw):
    """Beam -> prism -> three ribbons, horizontal. dests: [(x, y, width)] * 3."""
    i, o = a.face(cx, cy, size, fi, -1), a.face(cx, cy, size, fo, 1)
    a.beam_in(src, i, w_in, w0 * 1.5)
    for (x, y, w), col, k in sorted(zip(dests, (BLUE, AMBER, WHITE), (-1, 0, 1)), key=lambda t: t[2] == 0):
        dx = x - o[0]
        p0 = (o[0] - size * .02, o[1] + k * w0 * .55)
        a.ribbon(p0, (o[0] + dx * bend * .7, o[1] + (y - o[1]) * .12), (o[0] + dx * bend, y), (x, y), w0, w, col, a=ribbon_a, fade=fade)
    a.prism(cx, cy, size, ray=(i, o), **kw)


# ---------------------------------------------------------------- compositions
def wide_lockup(w, h):
    """Prism left, name right, spectrum wrapping the name."""
    a = Art(w, h)
    u = h / 430
    a.bg()
    a.blob(0, h * .55, w * .42, h * .9, "#6a3df0", .6)
    a.blob(w * .85, 0, w * .5, h * .8, "#1668d8", .55)
    a.blob(w * .95, h, w * .45, h * .6, "#8a4a10", .35)
    cx, cy, size = 205 * u, 92 * u, 268 * u
    a.rings(cx, cy, size, (1.5, 2.1, 2.9), .3, 1.3 * u)
    a.dust(60, (0, 0, w, h), 1.8 * u)
    optics(a, cx, cy, size, (-20 * u, 262 * u), [(w + 10, 52 * u, 74 * u), (w + 10, 330 * u, 46 * u), (w + 10, 398 * u, 56 * u)],
           54 * u, 7 * u, bend=.17, fade=.6)
    ww = w - 392 * u - 40 * u
    a.word(392 * u, 200 * u - ww * WM_H / WM_W / 2 - 8 * u, ww)
    return a


def wide_center(w, h):
    """Symmetrical: beam in from the left, spectrum out right, name beneath."""
    a = Art(w, h, 11)
    a.bg()
    cx, size = w / 2, h * .56
    cy = h * .1
    a.blob(0, h * .4, w * .5, h * .8, "#6a3df0", .65)
    a.blob(w, h * .1, w * .5, h * .8, "#1668d8", .5)
    a.blob(w, h * .75, w * .4, h * .5, "#8a4a10", .35)
    a.rings(cx, cy, size, (1.45, 2, 2.8, 3.8), .3, h / 330)
    a.dust(90, (0, 0, w, h * .8), h / 260)
    optics(a, cx, cy, size, (-w * .02, h * .47), [(w * 1.01, h * .1, h * .19), (w * 1.01, h * .345, h * .17), (w * 1.01, h * .59, h * .19)],
           h * .24, h * .02, fade=.7)
    a.fade(h * .56, h)
    ww = min(w * .6, h * 1.18)
    a.word(cx - ww / 2, h * .93 - ww * WM_H / WM_W, ww)
    return a


def small(w, h):
    a = Art(w, h)
    a.bg("#251b66", "#0b0824")
    a.blob(0, h / 2, w * .4, h, "#6a3df0", .6)
    a.blob(w, 0, w * .6, h, "#1668d8", .5)
    cx, cy, size = 78, 38, 112
    optics(a, cx, cy, size, (-8, 104), [(w + 5, 6, 26), (w + 5, 157, 16), (w + 5, 174, 16)], 24, 3, bend=.12, sw=.11, fade=.8)
    a.word(158, 84 - 290 * WM_H / WM_W / 2, 290, glow=.3)
    return a


def box_refraction(w, h):
    """Box A: the hero scene turned upright."""
    a = Art(w, h)
    u = w / 600
    a.bg()
    cx, size = w * .46, w * .62
    cy = h * .5 - size * .72
    m = cy + size * .47
    a.blob(0, m, w * .75, h * .4, "#6a3df0", .7)
    a.blob(w, h * .08, w * .8, h * .4, "#1668d8", .6)
    a.blob(w, h * .62, w * .6, h * .28, "#8a4a10", .4)
    a.rings(cx, cy, size, (1.4, 1.9, 2.6, 3.5), .32, 1.6 * u)
    a.dust(110, (0, 0, w, h * .8), 2.2 * u)
    optics(a, cx, cy, size, (-20 * u, m + 45 * u), [(w * 1.03, m - 215 * u, 120 * u), (w * 1.03, m - 12 * u, 100 * u), (w * 1.03, m + 195 * u, 120 * u)],
           110 * u, 13 * u, bend=.55, fade=.8)
    a.fade(h * .62, h * .84)
    a.add(f'<rect y="{h*.84-1}" width="{w}" height="{h*.16+2}" fill="#080618" opacity=".95"/>')
    ww = w * .8
    a.word((w - ww) / 2, h * .9 - ww * WM_H / WM_W, ww)
    return a


def box_cascade(w, h):
    """Box B: name up top, spectrum pouring out of the base to the bottom edge."""
    a = Art(w, h, 21)
    u = w / 600
    a.bg("#150f42", "#0a0722")
    cx, size = w / 2, w * .56
    ww = w * .8
    wy = h * .075
    cy = h * .3
    base = cy + size * H3
    a.blob(cx, cy + size * .3, w * .8, h * .38, "#5a35e0", .65)
    a.blob(0, h, w * .7, h * .4, "#1668d8", .55)
    a.blob(w, h, w * .7, h * .4, "#6d6a90", .4)
    a.rings(cx, cy, size, (1.35, 1.8, 2.4, 3.2), .34, 1.6 * u)
    a.dust(110, (0, h * .2, w, h), 2.2 * u)
    hub = (cx, base - size * .02)
    for x, col, k in ((w * .07, BLUE, -1), (w * .93, WHITE, 1), (cx, AMBER, 0)):
        a.ribbon((hub[0] + k * 9 * u, hub[1]), (cx + k * 12 * u, base + (h - base) * .5), (x, base + (h - base) * .42), (x, h * 1.02),
                 16 * u, 178 * u, col, fade=.72)
    top = (cx, cy)
    a.prism(cx, cy, size, ray=(top, (cx, base)))
    a.word((w - ww) / 2, wy, ww)
    return a


def box_signal(w, h):
    """Box C: closest to the hero art, controller shapes drawn into the beam."""
    a = Art(w, h, 8)
    u = w / 600
    a.bg("#241a66", "#080618")
    size = w * .84
    cx, cy = w * .54, h * .19
    m = cy + size * H3 * .55
    a.blob(0, m, w * .8, h * .5, "#7443ff", .75)
    a.blob(w, h * .1, w * .6, h * .4, "#1668d8", .6)
    a.rings(cx, cy, size, (1.25, 1.55, 1.95), .36, 1.6 * u)
    optics(a, cx, cy, size, (-30 * u, m + 60 * u), [(w * 1.06, m - 170 * u, 110 * u), (w * 1.06, m - 8 * u, 90 * u), (w * 1.06, m + 160 * u, 110 * u)],
           170 * u, 18 * u, sw=.07)
    for k, x, y, r, rot, al, so in (("x", 74, 400, 30, 12, 1, 0), ("o", 158, 300, 25, 0, 1, 0), ("s", 62, 268, 21, -14, .95, 0),
                                    ("t", 176, 178, 21, 14, .9, 0), ("o", 60, 120, 44, 0, .45, 7), ("s", 236, 82, 14, 20, .7, 1),
                                    ("x", 128, 212, 11, 30, .8, 0), ("t", 40, 560, 34, -12, .5, 5)):
        a.glyph(k, x * u, y * h / 900, r * u, rot, al, so * u)
    a.fade(h * .66, h * .84)
    a.add(f'<rect y="{h*.84-1}" width="{w}" height="{h*.16+2}" fill="#080618" opacity=".95"/>')
    ww = w * .8
    a.word((w - ww) / 2, h * .93 - ww * WM_H / WM_W, ww)
    return a


def hero(w=3840, h=1240):
    """No text. The prism sits inside Valve's centred 860 x 380 safe area."""
    a = Art(w, h, 3)
    a.bg()
    size = 385
    cx, cy = w / 2, h / 2 - size * H3 / 2
    a.blob(w * .08, h * .55, 1500, 900, "#6a3df0", .7)
    a.blob(w * .85, 0, 1500, 800, "#1668d8", .6)
    a.blob(w, h * .85, 1300, 650, "#8a4a10", .4)
    a.blob(cx, h / 2, 800, 620, "#2a62c8", .5)
    a.rings(cx, cy, size, (1.5, 2.1, 2.9, 4, 5.4, 7.2), .5, 2.5)
    a.dust(260, (0, 0, w, h), 4)
    optics(a, cx, cy, size, (-60, h * .62), [(w + 40, 170, 270), (w + 40, 590, 230), (w + 40, 1040, 270)], 330, 15, bend=.55, fade=.6)
    return a


def background(w=1438, h=810):
    a = Art(w, h, 9)
    a.bg("#151040", "#080618")
    a.blob(0, h * .4, w * .4, h * .8, "#6a3df0", .4)
    a.blob(w, h * .1, w * .4, h * .7, "#1668d8", .38)
    a.blob(w, h * .8, w * .3, h * .5, "#8a4a10", .25)
    a.rings(w / 2, 120, 520, (1, 1.4, 1.9, 2.6), .2, 1.5)
    a.dust(90, (0, 0, w, h), 1.8, a=.35)
    o = (w / 2 + 520 * .26, 120 + 520 * H3 * .52)
    for y, col in ((90, BLUE), (350, AMBER), (620, WHITE)):
        a.ribbon(o, (w * .7, o[1]), (w * .76, y), (w + 10, y), 3, 130, col, a=.2, fade=.8)
    a.fade(h * .6, h)
    return a


def mark(a, cx, cy, size, sw=.1):
    """Icon-style mark: straight rays, flat colour."""
    i, o = a.face(cx, cy, size, .56, -1), a.face(cx, cy, size, .52, 1)
    r = size * .78
    P = lambda pts, c: a.add(f'<path d="M{"L".join(f"{x:.1f} {y:.1f}" for x, y in pts)}Z" fill="{c}"/>')
    L, R = cx - r * 1.0, cx + r * 1.0
    P([(L, i[1] + size * .06), i, (i[0], i[1] + size * .035), (L, i[1] + size * .19)], "#8b5cff")
    for y0, y1, c in ((-.42, -.225, BLUE), (-.15, .045, AMBER), (.12, .315, WHITE)):
        P([o, (R, o[1] + y0 * size), (R, o[1] + y1 * size)], c)
    a.prism(cx, cy, size, sw=sw, ray=(i, o), glow=.0, fill=False)
    return L, R


def logo_wide():
    a = Art(1280, 300)
    mark(a, 196, 32, 248)
    a.word(424, 150 - 836 * WM_H / WM_W / 2, 836, glow=0)
    return a


def logo_stacked():
    a = Art(1000, 720)
    mark(a, 500, 40, 460)
    a.word(50, 484, 900, glow=0)
    return a


def icon(n, rounded):
    a = Art(n, n)
    i = "clip"
    a.defs.append(f'<clipPath id="{i}"><rect width="{n}" height="{n}" rx="{n*.21 if rounded else 0}"/></clipPath>')
    a.add(f'<g clip-path="url(#{i})">')
    a.bg("#251b66", "#0b0824")
    a.blob(0, n * .6, n * .6, n * .6, "#6a3df0", .5)
    a.blob(n, n * .2, n * .6, n * .6, "#1668d8", .4)
    mark(a, n / 2, n * .19, n * .68, sw=.12)
    a.add("</g>")
    return a


ASSETS = {
    "store/header_capsule_920x430.png": lambda: wide_lockup(920, 430),
    "store/small_capsule_462x174.png": lambda: small(462, 174),
    "store/main_capsule_1232x706.png": lambda: wide_center(1232, 706),
    "store/vertical_capsule_748x896.png": lambda: box_refraction(748, 896),
    "store/page_background_1438x810.png": background,
    "library/library_capsule_600x900.png": lambda: box_refraction(600, 900),
    "library/library_header_920x430.png": lambda: wide_lockup(920, 430),
    "library/library_hero_3840x1240.png": hero,
    "library/library_logo_1280x300.png": logo_wide,
    "library/library_logo_stacked_1000x720.png": logo_stacked,
    "icons/community_icon_184x184.jpg": lambda: icon(184, False),
    "icons/client_icon_512x512.png": lambda: icon(512, True),
    "alternates/box_b_cascade_600x900.png": lambda: box_cascade(600, 900),
    "alternates/box_c_signal_600x900.png": lambda: box_signal(600, 900),
    "alternates/vertical_b_cascade_748x896.png": lambda: box_cascade(748, 896),
    "alternates/header_b_centered_920x430.png": lambda: wide_center(920, 430),
}

if __name__ == "__main__":
    flt = sys.argv[1] if len(sys.argv) > 1 else ""
    for name, make in ASSETS.items():
        if flt not in name:
            continue
        p = OUT / name
        p.parent.mkdir(parents=True, exist_ok=True)
        im = make().render(0 if "logo" in name or "icon" in name else 2.5)
        want = tuple(map(int, p.stem.rsplit("_", 1)[1].split("x")))
        assert im.size == want, (name, im.size)
        if p.suffix == ".jpg":
            im.convert("RGB").save(p, quality=95, subsampling=0)
        else:
            im.save(p, optimize=True)
        print(name, im.size, im.mode, p.stat().st_size // 1024, "KB")
