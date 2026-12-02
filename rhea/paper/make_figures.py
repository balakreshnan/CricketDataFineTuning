#!/usr/bin/env python3
"""Static SVG figures for technical_paper.md (numbered in order of appearance in the paper).

Pure Python (standard library only). Reads the run data through the parsing functions of
../paper-report/build_report.py (imported, not modified, nothing regenerated) and writes
figures/fig1..fig4 as SVG. Re-runnable and deterministic: the same data gives the same bytes.

Usage:  python make_figures.py

Conventions
- Sizes are in points. Double-column figures are 496 pt wide (17.5 cm), single-column figures
  241 pt (8.5 cm); text is 7 to 8 pt at that size.
- One setting -> one colour, one marker, one hatch and one dash pattern in every figure.
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "paper-report"))
sys.dont_write_bytecode = True
import build_report as br  # noqa: E402  (parsing and aggregation only)

OUT = HERE / "figures"
FONT = "Arial, Helvetica, sans-serif"
MONO = "'Courier New', Courier, monospace"
INK = "#000000"
GREY = "#555555"
LIGHT = "#bbbbbb"
W2, W1 = 496.0, 241.0          # double- and single-column widths in pt
FS, FS_AX, FS_TAG = 7.5, 8.0, 8.5

# setting -> (label, colour, marker, hatch, dash).  Colours are the Okabe-Ito colour-blind-safe set.
SETS = {
    "0":     ("c = 0",          "#0072B2", "circle",   None,    None),
    "0.1":   ("c = 0.1",        "#E69F00", "square",   "fwd",   "6 2"),
    "0.4":   ("c = 0.4",        "#009E73", "tri",      "back",  "2 2"),
    "1.0":   ("c = 1.0",        "#CC79A7", "diamond",  "cross", "6 2 1.5 2"),
    "gated": ("accuracy-gated", "#D55E00", "tridown",  "horiz", "9 3"),
    "lagr":  ("target-length",  "#56B4E9", "pentagon", "vert",  "1 2.5"),
    "base":  ("base model",     "#000000", "cross",    None,    "4 3"),
}
ORDER = ["0", "0.1", "0.4", "1.0", "gated", "lagr"]
SHORT = {"0": "c = 0", "0.1": "c = 0.1", "0.4": "c = 0.4", "1.0": "c = 1.0", "gated": "gated", "lagr": "target"}


# ----------------------------------------------------------------------------------------------
# SVG helpers
# ----------------------------------------------------------------------------------------------
def f(x):
    """Fixed two-decimal number formatting, without negative zero."""
    s = "%.2f" % x
    return "0.00" if s == "-0.00" else s


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def num(x, d=0):
    return f"{x:,.{d}f}"


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.items = w, h, []

    def add(self, s):
        self.items.append(s)

    def line(self, x1, y1, x2, y2, stroke=INK, sw=0.6, dash=None, opacity=None):
        extra = (' stroke-dasharray="%s"' % dash if dash else "") + (' opacity="%s"' % opacity if opacity else "")
        self.add('<line x1="%s" y1="%s" x2="%s" y2="%s" stroke="%s" stroke-width="%s"%s/>' % (f(x1), f(y1), f(x2), f(y2), stroke, sw, extra))

    def rect(self, x, y, w, h, fill="none", stroke=INK, sw=0.6, dash=None, rx=0):
        extra = (' stroke-dasharray="%s"' % dash if dash else "") + (' rx="%s"' % rx if rx else "")
        self.add('<rect x="%s" y="%s" width="%s" height="%s" fill="%s" stroke="%s" stroke-width="%s"%s/>' % (f(x), f(y), f(w), f(h), fill, stroke, sw, extra))

    def path(self, d, fill="none", stroke=INK, sw=0.8, dash=None, opacity=None, join=True):
        extra = (' stroke-dasharray="%s"' % dash if dash else "") + (' opacity="%s"' % opacity if opacity else "")
        if join:
            extra += ' stroke-linejoin="round"'
        self.add('<path d="%s" fill="%s" stroke="%s" stroke-width="%s"%s/>' % (d, fill, stroke, sw, extra))

    def text(self, x, y, s, size=FS, anchor="start", fill=INK, weight=None, rot=None, family=FONT, style=None):
        extra = (' font-weight="%s"' % weight if weight else "") + (' font-style="%s"' % style if style else "")
        if rot is not None:
            extra += ' transform="rotate(%s %s %s)"' % (rot, f(x), f(y))
        self.add('<text x="%s" y="%s" font-family="%s" font-size="%s" text-anchor="%s" fill="%s"%s>%s</text>'
                 % (f(x), f(y), family, size, anchor, fill, extra, esc(s)))

    def marker(self, shape, x, y, r, colour, hollow=False, sw=0.7):
        fill = "#ffffff" if hollow else colour
        stroke = colour if hollow else "#ffffff"
        sw = 1.0 if hollow else 0.5
        if shape == "circle":
            self.add('<circle cx="%s" cy="%s" r="%s" fill="%s" stroke="%s" stroke-width="%s"/>' % (f(x), f(y), f(r), fill, stroke, sw))
            return
        if shape == "cross":
            a = r * 1.15
            self.add('<path d="M%s,%sL%s,%sM%s,%sL%s,%s" fill="none" stroke="%s" stroke-width="1.4" stroke-linecap="round"/>'
                     % (f(x - a), f(y - a), f(x + a), f(y + a), f(x - a), f(y + a), f(x + a), f(y - a), colour))
            return
        if shape == "square":
            q = r * 0.9
            pts = [(x - q, y - q), (x + q, y - q), (x + q, y + q), (x - q, y + q)]
        elif shape == "tri":
            q = r * 1.2
            pts = [(x, y - q), (x + q, y + q * 0.8), (x - q, y + q * 0.8)]
        elif shape == "tridown":
            q = r * 1.2
            pts = [(x, y + q), (x + q, y - q * 0.8), (x - q, y - q * 0.8)]
        elif shape == "diamond":
            q = r * 1.3
            pts = [(x, y - q), (x + q, y), (x, y + q), (x - q, y)]
        else:  # pentagon
            q = r * 1.2
            pts = [(x + q * math.sin(2 * math.pi * i / 5), y - q * math.cos(2 * math.pi * i / 5)) for i in range(5)]
        self.add('<polygon points="%s" fill="%s" stroke="%s" stroke-width="%s" stroke-linejoin="round"/>'
                 % (" ".join("%s,%s" % (f(a), f(b)) for a, b in pts), fill, stroke, sw))

    def bar(self, x, y, w, h, colour, hatch=None, stroke=INK, sw=0.5, hatch_ink="#ffffff"):
        self.rect(x, y, w, h, fill=colour, stroke="none", sw=0)
        if hatch:
            self.add('<rect x="%s" y="%s" width="%s" height="%s" fill="url(#h-%s-%s)" stroke="none"/>'
                     % (f(x), f(y), f(w), f(h), hatch, "w" if hatch_ink == "#ffffff" else "k"))
        self.rect(x, y, w, h, fill="none", stroke=stroke, sw=sw)

    def render(self):
        pats = []
        for ink, tag in (("#ffffff", "w"), ("#000000", "k")):
            sw = "1.1" if tag == "w" else "0.6"
            for name, d in (("fwd", "M-1,5L5,-1M0,8L8,0M3,9L9,3"), ("back", "M-1,3L5,9M0,0L8,8M3,-1L9,5"),
                            ("cross", "M0,4H8M4,0V8"), ("horiz", "M0,2H8M0,6H8"), ("vert", "M2,0V8M6,0V8"),
                            ("dots", "M2,2h0.01M6,6h0.01")):
                cap = ' stroke-linecap="round"' if name == "dots" else ""
                w_ = "1.6" if name == "dots" else sw
                pats.append('<pattern id="h-%s-%s" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="scale(0.6)">'
                            '<path d="%s" stroke="%s" stroke-width="%s" fill="none"%s/></pattern>' % (name, tag, d, ink, w_, cap))
        head = ('<svg xmlns="http://www.w3.org/2000/svg" width="%spt" height="%spt" viewBox="0 0 %s %s">\n'
                % (f(self.w), f(self.h), f(self.w), f(self.h)))
        return (head + "<defs>" + "".join(pats) + "</defs>\n"
                + '<rect x="0" y="0" width="%s" height="%s" fill="#ffffff"/>\n' % (f(self.w), f(self.h))
                + "\n".join(self.items) + "\n</svg>\n")


class Panel:
    """One plot area with a left and a bottom axis."""

    def __init__(self, svg, x0, y0, w, h, xdom, ydom, xlog=False, ylog=False):
        self.s, self.x0, self.y0, self.w, self.h = svg, x0, y0, w, h
        self.xdom, self.ydom, self.xlog, self.ylog = xdom, ydom, xlog, ylog

    def x(self, v):
        a, b = self.xdom
        t = (math.log(v) - math.log(a)) / (math.log(b) - math.log(a)) if self.xlog else (v - a) / (b - a)
        return self.x0 + t * self.w

    def y(self, v):
        a, b = self.ydom
        t = (math.log(v) - math.log(a)) / (math.log(b) - math.log(a)) if self.ylog else (v - a) / (b - a)
        return self.y0 + self.h - t * self.h

    def axes(self, xticks, yticks, xlabel=None, ylabel=None, xfmt=None, yfmt=None, grid=True, xlabels=True, ylab_dx=30):
        s = self.s
        for t in yticks:
            yy = self.y(t)
            if grid:
                s.line(self.x0, yy, self.x0 + self.w, yy, stroke="#dddddd", sw=0.4)
            s.line(self.x0 - 3, yy, self.x0, yy)
            s.text(self.x0 - 5, yy + 2.6, (yfmt or num)(t), anchor="end")
        for t in xticks:
            xx = self.x(t)
            s.line(xx, self.y0 + self.h, xx, self.y0 + self.h + 3)
            if xlabels:
                s.text(xx, self.y0 + self.h + 11.5, (xfmt or num)(t), anchor="middle")
        s.line(self.x0, self.y0, self.x0, self.y0 + self.h)
        s.line(self.x0, self.y0 + self.h, self.x0 + self.w, self.y0 + self.h)
        if xlabel:
            s.text(self.x0 + self.w / 2, self.y0 + self.h + 24, xlabel, size=FS_AX, anchor="middle")
        if ylabel:
            cx, cy = self.x0 - ylab_dx, self.y0 + self.h / 2
            s.text(cx, cy, ylabel, size=FS_AX, anchor="middle", rot=-90)

    def tag(self, label):
        """Panel label, placed above the plot area so that it never covers data."""
        self.s.text(self.x0, self.y0 - 5, label, size=FS_TAG, weight="bold")

    def polyline(self, pts, colour, sw=1.0, dash=None, opacity=None):
        d = "".join(("M" if i == 0 else "L") + f(self.x(a)) + "," + f(self.y(b)) for i, (a, b) in enumerate(pts))
        self.s.path(d, stroke=colour, sw=sw, dash=dash, opacity=opacity)


def label_bg(svg, x, y, s, anchor="end", size=FS):
    """Text on a white box, for labels that sit on top of bars or lines (width is an estimate)."""
    w = len(s) * size * 0.5 + 4
    x0 = x - w + 2 if anchor == "end" else x - 2
    svg.rect(x0, y - size + 0.5, w, size + 2.5, fill="#ffffff", stroke="none", sw=0)
    svg.text(x, y, s, anchor=anchor, size=size)


def legend(svg, x, y, keys, kind="marker", dy=10.5, box=None, labels=None, ncols=1, colw=84):
    """kind: marker | line | patch.  Returns the y below the last entry."""
    if box:
        svg.rect(x - 5, y - 9, box[0], box[1], fill="#ffffff", stroke=LIGHT, sw=0.5)
    nrows = -(-len(keys) // ncols)
    x_left = x
    for i, k in enumerate(keys):
        lab, col, shape, hatch, dash = SETS[k]
        x = x_left + (i // nrows) * colw
        yy = y + (i % nrows) * dy
        if kind == "marker":
            svg.marker(shape, x + 4, yy - 2.6, 3.0, col)
            tx = x + 12
        elif kind == "line":
            svg.line(x, yy - 2.6, x + 18, yy - 2.6, stroke=col, sw=1.5, dash=dash)
            svg.marker(shape, x + 9, yy - 2.6, 2.4, col)
            tx = x + 23
        else:
            svg.bar(x, yy - 7, 10, 7, col, hatch)
            tx = x + 14
        svg.text(tx, yy, (labels or {}).get(k, lab))
    return y + nrows * dy


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
D = br.build_data()
G = D["G"]
CK_ALL = D["ck"] + D["bl"]["gated"] + D["bl"]["lagr"]          # 22 cricket runs
GS_ALL = G["ev"] + G["bl"]                                      # 13 GSM8K runs
for r_ in CK_ALL + GS_ALL:
    r_["set"] = r_["c"] if r_["kind"] == "fixed" else r_["kind"]
CK_BASE = {"acc": D["base"]["acc"], "tok": D["base"]["tok"], "mwh": D["base"]["en"]["mwh"], "aps": D["base"]["en"]["aps"]}
GS_BASE = {"acc": G["base"]["sum"]["overall"]["acc"], "tok": G["base"]["sum"]["overall"]["tok"],
           "mwh": G["base"]["en"]["mwh"], "aps": G["base"]["en"]["aps"]}
REPORT = []     # lines printed at the end: the means each figure plots, for checking against the paper's tables


def acc(r):
    return r["sum"]["overall"]["acc"]


def tok(r):
    return r["sum"]["overall"]["tok"]


def by_set(runs, key):
    return [r for r in runs if r["set"] == key]


# ----------------------------------------------------------------------------------------------
# Figure 1: cricket, accuracy against tokens
# ----------------------------------------------------------------------------------------------
def fig1():
    s = Svg(W2, 238)
    a = Panel(s, 44, 18, 286, 180, (60, 1150), (94.6, 100.2), xlog=True)
    a.axes([70, 100, 200, 300, 500, 700, 1000], [95, 96, 97, 98, 99, 100], "Mean output tokens per answer (log scale)", "Held-out accuracy (%)")
    a.tag("(a)")
    for k in ORDER:
        for r in by_set(CK_ALL, k):
            s.marker(SETS[k][2], a.x(tok(r)), a.y(acc(r)), 3.3, SETS[k][1])
    legend(s, a.x(390), a.y(97.75), ORDER, box=(92, 68))
    b = Panel(s, 380, 18, 104, 180, (50, 2600), (85, 100.6), xlog=True)
    b.axes([100, 1000], [86, 88, 90, 92, 94, 96, 98, 100], "Tokens (log scale)", "Held-out accuracy (%)", ylab_dx=27)
    b.tag("(b)")
    s.rect(b.x(60), b.y(100.2), b.x(1150) - b.x(60), b.y(94.6) - b.y(100.2), stroke=GREY, sw=0.5, dash="2 2")
    s.text(b.x(62), b.y(94.6) + 9, "range of (a)", fill=GREY, size=7)
    for k in ORDER:
        for r in by_set(CK_ALL, k):
            s.marker(SETS[k][2], b.x(tok(r)), b.y(acc(r)), 2.0, SETS[k][1])
    s.marker("cross", b.x(CK_BASE["tok"]), b.y(CK_BASE["acc"]), 3.0, INK)
    s.text(b.x(CK_BASE["tok"]) - 6, b.y(CK_BASE["acc"]) + 2.6, "base model", anchor="end")
    REPORT.append("fig1 cricket base: %.2f%% / %s tokens; means: " % (CK_BASE["acc"], num(CK_BASE["tok"]))
                  + "; ".join("%s %.2f%% / %s" % (SHORT[k], mean(acc(r) for r in by_set(CK_ALL, k)), num(mean(tok(r) for r in by_set(CK_ALL, k)))) for k in ORDER))
    return s


# ----------------------------------------------------------------------------------------------
# Figure 2: GSM8K, accuracy against tokens (full range and zoom)
# ----------------------------------------------------------------------------------------------
def fig2():
    s = Svg(W2, 238)
    keys = ["0", "0.1", "0.4", "gated", "lagr"]

    def draw(p, rad, lo):
        for k in keys:
            for r in by_set(GS_ALL, k):
                col, shape = SETS[k][1], SETS[k][2]
                if r["doubled"] >= br.REP_MIN:
                    y0 = p.y(max(acc(r), lo))
                    s.line(p.x(tok(r)), y0, p.x(tok(r)), p.y(r["adj"]), stroke=col, sw=0.8, dash="2 1.5")
                    s.marker(shape, p.x(tok(r)), p.y(r["adj"]), rad, col, hollow=True)
                if acc(r) >= lo:
                    s.marker(shape, p.x(tok(r)), p.y(acc(r)), rad, col)
        s.marker("cross", p.x(GS_BASE["tok"]), p.y(GS_BASE["acc"]), rad * 0.9, INK)

    a = Panel(s, 44, 18, 200, 180, (70, 1000), (45, 101), xlog=True)
    a.axes([100, 200, 500, 1000], [50, 60, 70, 80, 90, 100], "Mean output tokens per answer (log scale)", "Test accuracy (%)")
    a.tag("(a)")
    draw(a, 3.0, 45)
    ly = legend(s, a.x(330), a.y(84), keys + ["base"], box=(84, 84))
    s.marker("circle", a.x(330) + 4, ly - 2.6, 3.0, GREY, hollow=True)
    s.text(a.x(330) + 12, ly, "estimate")
    b = Panel(s, 292, 18, 192, 180, (70, 1000), (91, 97.2), xlog=True)
    b.axes([100, 200, 500, 1000], [91, 92, 93, 94, 95, 96, 97], "Mean output tokens per answer (log scale)", "Test accuracy (%)", ylab_dx=26)
    b.tag("(b)")
    draw(b, 3.3, 91)
    s.text(b.x(GS_BASE["tok"]), b.y(GS_BASE["acc"]) - 7, "base model", anchor="middle")
    REPORT.append("fig2 gsm8k base: %.2f%% / %s tokens; harness means: " % (GS_BASE["acc"], num(GS_BASE["tok"]))
                  + "; ".join("%s %.2f%% / %s" % (SHORT[k], mean(acc(r) for r in by_set(GS_ALL, k)), num(mean(tok(r) for r in by_set(GS_ALL, k)))) for k in keys)
                  + "; estimates: " + ", ".join("%s %.2f -> %.2f" % (r["run"], acc(r), r["adj"]) for r in GS_ALL if r["doubled"] >= br.REP_MIN))
    return s


# ----------------------------------------------------------------------------------------------
# Figure 5: energy per correct answer and answers per second
# ----------------------------------------------------------------------------------------------
def fig5():
    s = Svg(W2, 326)
    cols = [("Cricket", CK_ALL, CK_BASE, ORDER, 44, 238), ("GSM8K", GS_ALL, GS_BASE, ["0", "0.1", "0.4", "gated", "lagr"], 318, 166)]
    rows = [("mwh", "Energy per correct answer (mWh)", 18, lambda r: r["en"]["mwh"], {"Cricket": (100, 20), "GSM8K": (45, 10)}),
            ("aps", "Answers per second", 178, lambda r: r["en"]["aps"], {"Cricket": (25, 5), "GSM8K": (30, 5)})]
    tags = iter(["(a) Cricket", "(b) GSM8K", "(c) Cricket", "(d) GSM8K"])
    for key, ylabel, y0, get, ymax in rows:
        for name, runs, base, keys, x0, w in cols:
            top, step = ymax[name]
            p = Panel(s, x0, y0, w, 118, (0, len(keys)), (0, top))
            p.axes([], [i * step for i in range(int(top / step) + 1)], None, ylabel if name == "Cricket" else None, ylab_dx=28)
            p.tag(next(tags))
            bw = w / len(keys) * 0.56
            vals = []
            for i, k in enumerate(keys):
                rs = by_set(runs, k)
                m = mean(get(r) for r in rs)
                vals.append("%s %.2f" % (SHORT[k], m))
                cx = p.x(i + 0.5)
                s.bar(cx - bw / 2, p.y(m), bw, p.y(0) - p.y(m), SETS[k][1], SETS[k][3])
                n = len(rs)
                for j, r in enumerate(rs):
                    dx = (j - (n - 1) / 2) * min(5.0, bw / (n + 0.5))
                    s.add('<circle cx="%s" cy="%s" r="1.7" fill="#000000" stroke="#ffffff" stroke-width="0.5"/>' % (f(cx + dx), f(p.y(get(r)))))
                s.text(cx, y0 + 118 + 11.5, SHORT[k], anchor="middle")
                if key == "mwh" and any(r["doubled"] >= br.REP_MIN for r in rs) and name == "GSM8K":
                    s.text(cx, p.y(max(get(r) for r in rs)) - 4, "*", size=11, anchor="middle", weight="bold")
            yb = p.y(base[key])
            s.line(x0, yb, x0 + w, yb, stroke=INK, sw=0.9, dash=SETS["base"][4])
            label_bg(s, x0 + w - 3, yb + 9.5, "base model %s" % num(base[key], 1))
            REPORT.append("fig5 %s %s: base %.2f; means: %s" % (name, key, base[key], "; ".join(vals)))
    return s


# ----------------------------------------------------------------------------------------------
# Figure 6: training dynamics on cricket
# ----------------------------------------------------------------------------------------------
def fig6():
    s = Svg(W2, 228)
    panels = [("(a)", 2, "Mean output tokens per sampled answer (log scale)", 44, (50, 2600), True, [50, 100, 200, 500, 1000, 2000]),
              ("(b)", 3, "Step time (s)", 292, (0, 285), False, [0, 50, 100, 150, 200, 250])]
    for tag, col, ylabel, x0, ydom, ylog, yt in panels:
        p = Panel(s, x0, 18, 192, 172, (1, 60), ydom, ylog=ylog)
        p.axes([1, 10, 20, 30, 40, 50, 60], yt, "Training step", ylabel, ylab_dx=31)
        p.tag(tag)
        for k in ORDER:
            rs = by_set(CK_ALL, k)
            for r in rs:
                p.polyline([(row[0], row[col]) for row in r["train"]], SETS[k][1], sw=0.45, opacity="0.35")
        for k in ORDER:
            rs = by_set(CK_ALL, k)
            m = [(st, mean(r["train"][st - 1][col] for r in rs)) for st in range(1, 61)]
            p.polyline(m, SETS[k][1], sw=1.5, dash=SETS[k][4])
            for st in (10, 20, 30, 40, 50, 60):
                s.marker(SETS[k][2], p.x(st), p.y(m[st - 1][1]), 2.3, SETS[k][1])
            if col == 3:
                REPORT.append("fig6 step time, mean of steps 51-60, %s: %.1f s" % (SHORT[k], mean(v for st, v in m if st > 50)))
        if col == 3:
            legend(s, p.x(11.5), p.y(270), ORDER, kind="line", box=(160, 35), ncols=2, colw=78)
    return s


# ----------------------------------------------------------------------------------------------
# Figure 7: where step time goes (cricket, fixed coefficients)
# ----------------------------------------------------------------------------------------------
PHASES = [("gen", "generation", "#4d4d4d", None), ("refit", "weight synchronisation", "#ffffff", "fwd"),
          ("logp", "log-probabilities", "#9a9a9a", None), ("train", "policy update", "#e2e2e2", "dots"),
          ("misc", "other", "#ffffff", None)]


def fig7():
    s = Svg(W1, 222)
    p = Panel(s, 36, 52, 197, 132, (0, 9), (0, 110))
    p.axes([], [0, 20, 40, 60, 80, 100], None, "Seconds per training step", ylab_dx=25)
    coefs = ["0", "0.1", "0.4", "1.0"]
    for gi, (rng, glabel) in enumerate((("all", "steps 2-60"), ("late", "steps 51-60"))):
        for i, c in enumerate(coefs):
            ph = D["phase"][c][rng]
            cx = p.x(gi * 4.6 + i + 0.7)
            bw = 15.0
            base = 0.0
            for key, _, col, hatch in PHASES:
                v = ph[key]
                s.bar(cx - bw / 2, p.y(base + v), bw, p.y(base) - p.y(base + v), col, hatch, hatch_ink="#000000")
                base += v
            s.text(cx, p.y(base) - 3, num(base, 1), anchor="middle", size=7)
            s.text(cx, p.y(0) + 10.5, c, anchor="middle")
            REPORT.append("fig7 %s c=%s: total %.1f s; generation %.0f%%, weight sync %.0f%% (%.1f s)" % (glabel, c, base, ph["gen"] / base * 100, ph["refit"] / base * 100, ph["refit"]))
        mid = (p.x(gi * 4.6 + 0.7) + p.x(gi * 4.6 + 3.7)) / 2
        s.text(mid, p.y(0) + 21.5, "c,  " + glabel, anchor="middle", size=FS_AX)
    for i, (key, lab, col, hatch) in enumerate(PHASES):
        x = 36 + (i // 3) * 92
        y = 13 + (i % 3) * 11
        s.bar(x, y - 7, 10, 7, col, hatch, hatch_ink="#000000")
        s.text(x + 13, y, lab)
    return s


# ----------------------------------------------------------------------------------------------
# Figure 3: adaptive baselines on cricket
# ----------------------------------------------------------------------------------------------
def fig3():
    s = Svg(W2, 210)
    lg, gt = D["bl"]["lagr"], D["bl"]["gated"]
    dashes = [None, "5 2", "1.5 2"]
    col = SETS["lagr"][1]
    a = Panel(s, 40, 18, 132, 150, (1, 60), (0, 1.0))
    a.axes([1, 20, 40, 60], [0, 0.2, 0.4, 0.6, 0.8, 1.0], "Training step", "Length coefficient c", yfmt=lambda v: "%.1f" % v, ylab_dx=25)
    a.tag("(a) target-length")
    for r, d in zip(lg, dashes):
        a.polyline([(x[0], x[3]) for x in r["ctrl"]], col, sw=1.4, dash=d)
    for i, (r, d) in enumerate(zip(lg, dashes)):
        yy = a.y(0.27) + i * 10
        s.line(a.x(34), yy - 2.6, a.x(34) + 18, yy - 2.6, stroke=col, sw=1.4, dash=d)
        s.text(a.x(34) + 22, yy, "seed %d" % r["seed"])
    b = Panel(s, 214, 18, 132, 150, (1, 60), (50, 2000), ylog=True)
    b.axes([1, 20, 40, 60], [50, 100, 200, 500, 1000, 2000], "Training step", "Tokens, correct answers (log)", ylab_dx=29)
    b.tag("(b) target-length")
    for r, d in zip(lg, dashes):
        b.polyline([(x[0], x[2]) for x in r["ctrl"]], col, sw=1.4, dash=d)
    s.line(b.x0, b.y(br.TARGET_TOKENS), b.x0 + b.w, b.y(br.TARGET_TOKENS), stroke=INK, sw=0.8, dash="4 3")
    lx, ly = b.x(22), b.y(1300)
    s.line(lx, ly - 2.6, lx + 18, ly - 2.6, stroke=INK, sw=0.8, dash="4 3")
    s.text(lx + 22, ly, "target, %d tokens" % br.TARGET_TOKENS)
    # (c) gate state per step for the three accuracy-gated runs
    c = Panel(s, 388, 18, 96, 150, (0.5, 60.5), (0, 3))
    s.text(c.x0 - 32, c.y0 - 5, "(c) accuracy-gated", size=FS_TAG, weight="bold")
    gcol = SETS["gated"][1]
    for i, r in enumerate(gt):
        ytop, ybot = c.y(2.85 - i * 0.82), c.y(2.85 - i * 0.82 - 0.5)
        start = None
        for x in r["ctrl"] + [[61, 0, 0, 0]]:           # contiguous open spans are drawn as one rectangle
            if x[3] > 0 and start is None:
                start = x[0]
            elif x[3] <= 0 and start is not None:
                s.rect(c.x(start - 0.5), ytop, c.x(x[0] - 0.5) - c.x(start - 0.5), ybot - ytop, fill=gcol, stroke="none", sw=0)
                start = None
        s.rect(c.x(0.5), ytop, c.w, ybot - ytop, stroke=INK, sw=0.5)
        s.text(c.x0 - 4, (ytop + ybot) / 2 + 2.6, "seed %d" % r["seed"], anchor="end")
        on = sum(1 for x in r["ctrl"] if x[3] > 0)
        first = next(x[0] for x in r["ctrl"] if x[3] > 0)
        REPORT.append("fig3 %s: gate first open at step %d, open for %d of 60 steps" % (r["run"], first, on))
    for t in (1, 20, 40, 60):
        s.line(c.x(t), c.y0 + c.h, c.x(t), c.y0 + c.h + 3)
        s.text(c.x(t), c.y0 + c.h + 11.5, str(t), anchor="middle")
    s.line(c.x0, c.y0 + c.h, c.x0 + c.w, c.y0 + c.h)
    s.text(c.x0 + c.w / 2, c.y0 + c.h + 24, "Training step", size=FS_AX, anchor="middle")
    s.rect(c.x0 + 2, c.y(0.25) - 7, 10, 7, fill=gcol, stroke=INK, sw=0.5)
    s.text(c.x0 + 15, c.y(0.25), "c = 0.4")
    s.rect(c.x0 + 52, c.y(0.25) - 7, 10, 7, fill="#ffffff", stroke=INK, sw=0.5)
    s.text(c.x0 + 65, c.y(0.25), "c = 0")
    for r in lg:
        pk = max(r["ctrl"], key=lambda x: x[3])
        REPORT.append("fig3 %s: coefficient peak %.2f at step %d, final %.2f; correct-answer tokens at step 60: %.0f; held-out tokens %.0f"
                      % (r["run"], pk[3], pk[0], r["ctrl"][-1][3], r["ctrl"][-1][2], tok(r)))
    return s


# ----------------------------------------------------------------------------------------------
# Figure 4: answer repetition
# ----------------------------------------------------------------------------------------------
def fig4():
    s = Svg(W2, 262)
    names = {"sweep-c0.4-s2": ("Cricket, seed 2", "fixed c = 0.4"), "gated-c0.4-s3": ("Cricket, seed 3", "accuracy-gated 0.4"),
             "gsm8k-c0.1-s3": ("GSM8K, seed 3", "fixed c = 0.1"), "gsm8k-c0.4-s3": ("GSM8K, seed 3", "fixed c = 0.4")}
    runs = {r["run"]: r for r in CK_ALL + GS_ALL}
    p = Panel(s, 44, 26, 440, 118, (0, 4), (0, 100))
    p.axes([], [0, 20, 40, 60, 80, 100], None, "Accuracy (%)", ylab_dx=28)
    kinds = [("harness (4 answers per question)", "#4d4d4d", None), ("estimate, doubled answers counted", "#ffffff", "fwd"),
             ("raw text (1 answer per question)", "#c8c8c8", "dots")]
    bw = 24.0
    for i, (run, (l1, l2)) in enumerate(names.items()):
        r = runs[run]
        raw = br.RAW_TEXT_CHECK.get(run)
        vals = [acc(r), r["adj"], raw["acc"] if raw else None]
        cx = p.x(i + 0.5)
        for j, v in enumerate(vals):
            bx = cx + (j - 1) * (bw + 4) - bw / 2
            if v is None:
                s.text(bx + bw / 2, p.y(0) - 4, "not run", anchor="middle", fill=GREY, size=7)
                continue
            s.bar(bx, p.y(v), bw, p.y(0) - p.y(v), kinds[j][1], kinds[j][2], hatch_ink="#000000")
            s.text(bx + bw / 2, p.y(v) - 3, "%.2f" % v, anchor="middle", size=7)
        s.text(cx, p.y(0) + 11, l1, anchor="middle")
        s.text(cx, p.y(0) + 20.5, l2, anchor="middle")
        REPORT.append("fig4 %s: harness %.2f, estimate %.2f, raw text %s; doubled %d of %d wrong"
                      % (run, vals[0], vals[1], ("%.2f" % vals[2]) if vals[2] is not None else "not run", r["doubled"], r["wrong"]))
    for j, (lab, col, hatch) in enumerate(kinds):
        x = 48 + j * 148
        s.bar(x, 6, 10, 7, col, hatch, hatch_ink="#000000")
        s.text(x + 13, 13, lab)
    # schematic strip
    y0, h = 188, 62
    boxes = [(44, 150, "Raw model output", ["... Output 3.</think>3", "Final answer: 3</think>3", "Final answer: 3"], True),
             (212, 78, "Server parser", ["removes the", "</think> markers"], False),
             (308, 86, "Copies run together", ["Final answer: 33"], True),
             (412, 72, "Exact check", ["33 ≠ 3", "marked wrong"], False)]
    for i, (x, w, title, lines, mono) in enumerate(boxes):
        s.rect(x, y0, w, h, fill="#f4f4f4", stroke=INK, sw=0.6, rx=3)
        s.text(x + w / 2, y0 + 12, title, anchor="middle", weight="bold")
        for j, ln in enumerate(lines):
            s.text(x + w / 2, y0 + 27 + j * 10.5, ln, anchor="middle", family=MONO if mono else FONT, size=7.2 if mono else FS)
        if i:
            px = boxes[i - 1][0] + boxes[i - 1][1]
            ym = y0 + h / 2
            s.line(px + 3, ym, x - 5, ym, sw=0.9)
            s.path("M%s,%sL%s,%sL%s,%sz" % (f(x - 2), f(ym), f(x - 7), f(ym - 3), f(x - 7), f(ym + 3)), fill=INK, stroke="none", sw=0)
    s.text(44, y0 - 6, "(b)", size=FS_TAG, weight="bold")
    s.text(30, 13, "(a)", size=FS_TAG, weight="bold")
    return s


FIGS = [("fig1_cricket_accuracy_tokens", fig1), ("fig2_gsm8k_accuracy_tokens", fig2), ("fig3_adaptive_baselines", fig3),
        ("fig4_answer_repetition", fig4), ("fig5_energy_throughput", fig5), ("fig6_training_dynamics", fig6),
        ("fig7_step_time_breakdown", fig7)]


def main():
    OUT.mkdir(exist_ok=True)
    for name, fn in FIGS:
        svg = fn().render()
        with open(OUT / (name + ".svg"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(svg)
        print("wrote figures/%s.svg (%d bytes)" % (name, len(svg.encode("utf-8"))))
    print("\nValues plotted (compare with the tables of technical_paper.md):")
    for line in REPORT:
        print("  " + line)


if __name__ == "__main__":
    main()
