# /// script
# requires-python = ">=3.11"
# dependencies = ["fonttools==4.69.1", "resvg-py==0.5.0", "uharfbuzz==0.57.0"]
# ///
"""uv run benchmarks/cards/pareto.py: score against average time per equation, as SVG and PNG.

Use EqFind's recorded thread count. Other solvers' scores and times come
from SRBF, on different hardware and random draws of the same suites.
Lines join each solver's non-dominated settings; nothing in between was run.
"""

import argparse
import hashlib
import json
from math import ceil, log10
from pathlib import Path
from urllib.request import urlopen
from xml.sax.saxutils import escape

import resvg_py
import uharfbuzz as hb
from fontTools.pens.svgPathPen import SVGPathPen

HERE = Path(__file__).resolve().parent
FONT_URL = ('https://raw.githubusercontent.com/google/fonts/ba5b6e57f9ba58c967fbe54dafb5eaa12fcc77c9/'
            'ofl/geist/Geist%5Bwght%5D.ttf')
FONT_SHA = '73894e0448cae90a92b6c2f8732b7bb9acb7b94c418bff559dad4a18e1de9659'
STYLES = {'bold': (620, -.032), 'body': (455, -.017)}  # weight, tracking in em

INK, SOFT, GRID, PAPER = '#14181f', '#6b7480', '#e9ecf0', '#ffffff'
GREEN, BLUE, SKY, PURPLE, ORANGE, GREY = '#00a27a', '#2563eb', '#6aa9f7', '#7c5cf0', '#f0752e', '#b4bbc5'
LEFT, RIGHT, TOP, BOTTOM = 128, 1268, 214, 842
GAP = 32  # between the baselines of neighbouring labels
NOTE = 'Fit times use the 262-problem SRBF timing set. Hardware varies by solver.'


def load_fonts(path):
    """Use the pinned SIL Open Font License face for both weights."""
    if path is None:
        with urlopen(FONT_URL, timeout=30) as src:
            data = src.read()
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != FONT_SHA:
        raise ValueError('Unexpected Geist font contents')
    face = hb.Face(data)
    fonts = {}
    for style, (weight, _) in STYLES.items():
        font = hb.Font(face)
        font.set_variations({'wght': weight})
        fonts[style] = font
    return fonts


class Sheet:
    SIZE = 1600, 1040

    def __init__(self, fonts, title, note, description):
        self.fonts = fonts
        self.title, self.description, self.glyphs = title, description, {}
        self.layers = [f'<rect width="{self.SIZE[0]}" height="{self.SIZE[1]}" fill="{PAPER}"/>']
        self.text(64, 84, 50, title, INK, 'bold')
        self.text(64, 130, 29, note, SOFT)

    def path(self, d, stroke, weight):
        self.layers.append(f'<path d="{d}" stroke="{stroke}" stroke-width="{weight}" '
                           'stroke-linecap="round" fill="none"/>')

    def dot(self, x, y, r, color):
        self.layers.append(f'<circle cx="{x:g}" cy="{y:g}" r="{r}" fill="{color}"/>')

    def shape(self, text, style):
        font = self.fonts[style]
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(font, buf)
        tracking = font.face.upem * STYLES[style][1]
        x, glyphs = 0, []
        for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
            if not info.codepoint:
                raise ValueError(f'Missing glyph in {style}: {text[info.cluster]}')
            glyphs.append((info.codepoint, x + pos.x_offset, pos.y_offset))
            x += pos.x_advance + tracking
        return glyphs, (x - tracking) / font.face.upem

    def text(self, x, y, size, text, color=INK, style='body', *, anchor=0, behind=False):
        """Shape mixed runs on one baseline, optionally clearing gridlines behind them."""
        runs = [(text, style, color)] if isinstance(text, str) else text
        shaped = [self.shape(s, st) for s, st, _ in runs]
        width = size * sum(w for _, w in shaped)
        x -= anchor * width
        if behind:
            self.layers.append(f'<rect x="{x-5:.1f}" y="{y-.8*size:.1f}" width="{width+10:.1f}" '
                               f'height="{1.1*size:.1f}" fill="{PAPER}"/>')
        for (s, st, ink), (glyphs, advance) in zip(runs, shaped):
            font = self.fonts[st]
            scale = size / font.face.upem
            self.layers.append(f'<g aria-label="{escape(s)}" fill="{ink}" '
                               f'transform="translate({x:.3f} {y}) scale({scale:.8f} {-scale:.8f})">')
            for gid, dx, dy in glyphs:
                key = f'{st}-{gid}'
                if key not in self.glyphs:
                    pen = SVGPathPen(None, precision=2)
                    font.draw_glyph_with_pen(gid, pen)
                    self.glyphs[key] = pen.getCommands()
                if self.glyphs[key]:
                    self.layers.append(f'<use xlink:href="#{key}" x="{dx:.2f}" y="{dy}"/>')
            self.layers.append('</g>')
            x += advance * size

    def save(self, stem):
        # Embed reusable glyph outlines so the SVG needs no installed fonts.
        outlines = '\n'.join(f'<path id="{k}" d="{d}"/>' for k, d in self.glyphs.items() if d)
        body = '\n'.join(self.layers)
        w, h = self.SIZE
        svg = f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{w*3//2}" height="{h*3//2}" viewBox="0 0 {w} {h}" role="img">
<title>{escape(self.title)}</title>
<desc>{escape(self.description)}</desc>
<defs>
{outlines}
</defs>
{body}
</svg>
'''
        png = resvg_py.svg_to_bytes(svg_string=svg)
        (HERE / f'{stem}.svg').write_text(svg, encoding='utf-8')
        (HERE / f'{stem}.png').write_bytes(png)
        print(f'{stem}.svg + {stem}.png')


def frontier(points):
    """Settings that no other setting of the same solver beats on both time and score."""
    best, kept = -1, []
    for point in sorted(points, key=lambda p: (p[0], -p[1])):
        if point[1] > best:
            best = point[1]
            kept.append(point)
    return kept


def seconds(t):
    return f'{1000*t:.0f} ms' if t < 1 else f'{t:.2g} s' if t < 100 else f'{t:.0f} s'


def spread(labels):
    """Move labels apart vertically, as little as a simple pass allows."""
    labels = sorted(labels, key=lambda row: row[1])
    for _ in range(200):
        moved = False
        for a, b in zip(labels, labels[1:]):
            near = abs(a[0]-b[0]) < 330
            if near and b[1]-a[1] < GAP-.01:
                shift = (GAP-(b[1]-a[1]))/2
                a[1], b[1], moved = a[1]-shift, b[1]+shift, True
        if not moved:
            break
    return labels


def chart(root, fonts, run):
    data = json.loads((root/run/'frontier.json').read_text())
    count = data['problems']
    colors = {'Flash-ANSR T8-120M + PySR': BLUE, 'Flash-ANSR T8-120M': SKY, 'PySR': PURPLE, 'Operon': ORANGE}
    names = {'Flash-ANSR T8-120M + PySR': 'Flash-ANSR + PySR', 'Flash-ANSR T8-120M': 'Flash-ANSR', 'uDSR*': 'uDSR',
             'E2E 93M': 'E2E', 'NeSymReS 26M': 'NeSymReS'}
    left_out = ('Oracle', 'Flash-ANSR T8-3M', 'Flash-ANSR T8-20M')
    ours = ('EqFind', GREEN, frontier((m['mean_s'], m['score']) for m in data['EqFind'].values()))
    others = [(names.get(k, k), colors.get(k, GREY), frontier((t, s) for _, t, s in curve))
              for k, curve in data['rivals'].items() if k not in left_out]
    workers = data['protocol']['threads_per_fit']
    unit = 'thread' if workers == 1 else 'threads'
    measure = 'Numeric recovery score'
    ms = data['EqFind']['default']['median_s']*1000
    subtitle = f'{count:,} equations · {data["catalogs"]} catalogs · EqFind median: {ms:.2f} ms on {workers} CPU {unit}'
    axis = 'Mean fit time on the SRBF timing set, log scale'
    scores = '; '.join(f'{name}: {p[-1][1]:.2%} at {seconds(p[-1][0])}' for name, _, p in (ours, *others))
    c = Sheet(fonts, f'SRBF: {measure.lower()} vs. fit time', subtitle,
              f'{subtitle}. {NOTE} Up and to the left is better. {scores}')
    low, high = -2.2, 3
    x = lambda t: LEFT+(log10(t)-low)/(high-low)*(RIGHT-LEFT)
    y = lambda share: BOTTOM-(BOTTOM-TOP)*share
    for k in range(0, 101, 20):
        c.path(f'M{LEFT} {y(k/100):.1f}H{RIGHT}', GRID if k else '#c9cfd7', 2)
        c.text(LEFT-20, y(k/100)+9, 26, f'{k}%', SOFT, anchor=1)
    for k in range(ceil(low), int(high)+1):
        c.path(f'M{x(10**k):.1f} {TOP}V{BOTTOM}', GRID, 2)
        c.text(x(10**k), BOTTOM+41, 26, f'{10**k:,} s' if k >= 0 else f'{1000*10**k:.0f} ms', SOFT, anchor=.5)
    c.text(LEFT, TOP-36, 26, measure, INK, 'bold')
    c.text((LEFT+RIGHT)/2, BOTTOM+84, 28, axis, INK, 'bold', anchor=.5)

    labels = []
    for name, ink, points in sorted(others, key=lambda s: s[1] != GREY):
        quiet = ink == GREY
        c.path('M'+'L'.join(f'{x(t):.1f} {y(s):.1f}' for t, s in points), ink, 2.5 if quiet else 4)
        for t, s in points:
            c.dot(x(t), y(s), 4 if quiet else 6.5, ink)
        t, s = points[-1]
        labels.append([x(t)+30, y(s)+9, name, f'  {s:.2%}', ink, (x(t), y(s))])
    for at, base, name, result, ink, (px, py) in spread(labels):
        quiet = ink == GREY
        if abs(base-9-py) > 6:
            c.path(f'M{px+9:.1f} {py:.1f}L{at-7:.1f} {base-9:.1f}', GREY, 1.5)
        c.text(at, base, 26, [(name, 'body' if quiet else 'bold', SOFT if quiet else ink), (result, 'body', SOFT)],
               behind=True)

    name, ink, points = ours
    if len(points) > 1:
        c.path('M'+'L'.join(f'{x(t):.1f} {y(s):.1f}' for t, s in points), ink, 7)
    for t, s in points:
        c.layers.append(f'<circle cx="{x(t):.1f}" cy="{y(s):.1f}" r="13" fill="{ink}" stroke="{PAPER}" stroke-width="4"/>')
    t, s = points[-1]
    c.text(x(t)+26, y(s)+13, 44, [(name, 'bold', ink), (f'  {s:.2%}', 'body', INK)], behind=True)
    c.text((LEFT+RIGHT)/2, 986, 22, NOTE, SOFT, anchor=.5)
    return c


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('--data', type=Path, default=HERE.parent, help='folder containing the benchmark runs')
    cli.add_argument('--run', default='srbf-2026-09', help='run directory under --data containing frontier.json')
    cli.add_argument('--font', type=Path, help='local copy of the pinned Geist font for offline rendering')
    args = cli.parse_args()
    chart(args.data, load_fonts(args.font), args.run).save('benchmark')
