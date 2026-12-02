#!/usr/bin/env python
"""Figure for the editorial controls: accuracy against mean output tokens for the unadapted checkpoint under four
conditions (4k, concise prompt 4k, 16k, 32k) and every trained adapter, cricket and GSM8K.

usage: python make_control_figure.py     reads results/analysis/per_run.tsv, writes figures/fig_controls.svg
Standard library only, deterministic. Prints the plotted values.
"""
import csv
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(HERE, "results", "analysis", "per_run.tsv")), delimiter="\t"))
# categorical slots (validated palette, light surface); base conditions in ink, distinguished by marker and label
COL = {"c=0": "#2a78d6", "c=0.1": "#eb6834", "c=0.4": "#1baf7a", "c=1.0": "#eda100"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BASE = {"base": ("4k", "x"), "base concise 4k": ("concise prompt, 4k", "d"), "base 16k": ("16k", "s"), "base 32k": ("32k", "s")}
W, H, M = 560, 410, dict(l=58, r=18, t=50, b=52)
XT = [50, 100, 200, 500, 1000, 2000]


def panel(task, title, ymin, ymax, yt, x0):
    out = [f'<text x="{x0 + M["l"]}" y="18" font-size="14" font-weight="600" fill="{INK}">{title}</text>']
    lx = lambda v: x0 + M["l"] + (math.log10(v) - math.log10(40)) / (math.log10(2600) - math.log10(40)) * (W - M["l"] - M["r"])
    ly = lambda v: M["t"] + (1 - (v - ymin) / (ymax - ymin)) * (H - M["t"] - M["b"])
    for t in yt:
        out.append(f'<line x1="{x0 + M["l"]}" x2="{x0 + W - M["r"]}" y1="{ly(t):.1f}" y2="{ly(t):.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{x0 + M["l"] - 6}" y="{ly(t) + 4:.1f}" text-anchor="end" font-size="11" fill="{MUTED}">{t}</text>')
    for t in XT:
        out.append(f'<text x="{lx(t):.1f}" y="{H - M["b"] + 16}" text-anchor="middle" font-size="11" fill="{MUTED}">{t:,}</text>')
    out.append(f'<text x="{x0 + (W + M["l"] - M["r"]) / 2}" y="{H - 14}" text-anchor="middle" font-size="11" fill="{MUTED}">mean output tokens per answer (log scale)</text>')
    out.append(f'<text x="{x0 + 14}" y="{M["t"] - 10}" font-size="11" fill="{MUTED}">accuracy %</text>')
    below = 0
    for r in rows:
        if r["task"] != task or r["kind"] not in ("sweep", "base", "control"):
            continue
        s, acc, tok = r["setting"], float(r["accuracy_pct"]), float(r["mean_tokens"])
        if s in COL:
            if acc < ymin:
                below += 1
                continue
            out.append(f'<circle cx="{lx(tok):.1f}" cy="{ly(acc):.1f}" r="4.5" fill="{COL[s]}" stroke="#fcfcfb" stroke-width="2"><title>{r["name"]}: {acc}% , {tok:.0f} tokens</title></circle>')
            print(task, r["name"], acc, round(tok))
    seen = {}
    for r in rows:
        if r["task"] == task and r["setting"] in BASE:
            seen.setdefault(r["setting"], []).append((float(r["accuracy_pct"]), float(r["mean_tokens"])))
    for s, pts in seen.items():
        acc, tok = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
        lab, mk = BASE[s]
        x, y = lx(tok), ly(acc)
        if mk == "x":
            out.append(f'<path d="M{x - 5:.1f},{y - 5:.1f}L{x + 5:.1f},{y + 5:.1f}M{x - 5:.1f},{y + 5:.1f}L{x + 5:.1f},{y - 5:.1f}" stroke="{INK}" stroke-width="2"/>')
        elif mk == "d":
            out.append(f'<path d="M{x:.1f},{y - 6:.1f}L{x + 6:.1f},{y:.1f}L{x:.1f},{y + 6:.1f}L{x - 6:.1f},{y:.1f}Z" fill="#fcfcfb" stroke="{INK}" stroke-width="2"/>')
        else:
            out.append(f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" fill="#fcfcfb" stroke="{INK}" stroke-width="2"/>')
        anchor, dx = ("end", -10) if tok > 900 else ("start", 10)
        out.append(f'<text x="{x + dx:.1f}" y="{y + 4:.1f}" text-anchor="{anchor}" font-size="11" fill="{INK}">base, {lab}</text>')
        print(task, "base", lab, round(acc, 2), round(tok))
    if below:
        out.append(f'<text x="{x0 + M["l"] + 6}" y="{H - M["b"] - 6}" font-size="10.5" fill="{MUTED}">{below} repetition-affected run(s) below this range (harness scores in Table 2)</text>')
    return out


svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {2 * W} {H + 30}" width="{2 * W}" height="{H + 30}" font-family="Arial, Helvetica, sans-serif">',
       f'<rect width="{2 * W}" height="{H + 30}" fill="#fcfcfb"/>']
svg += panel("cricket", "(a) Cricket, 600 questions x 4 answers", 84, 100.5, [84, 88, 92, 96, 100], 0)
svg += panel("gsm8k", "(b) GSM8K, 1,319 questions x 4 answers", 90, 97.5, [90, 92, 94, 96], W)
x = M["l"]
for name, col in COL.items():
    svg.append(f'<circle cx="{x}" cy="{H + 14}" r="4.5" fill="{col}"/><text x="{x + 9}" y="{H + 18}" font-size="11" fill="{INK}">adapter, {name}</text>')
    x += 118
svg.append(f'<text x="{x + 10}" y="{H + 18}" font-size="11" fill="{MUTED}">black markers: unadapted checkpoint (labelled); one marker per trained adapter</text>')
svg.append("</svg>")
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
open(os.path.join(HERE, "figures", "fig_controls.svg"), "w", encoding="utf-8", newline="\n").write("\n".join(svg) + "\n")
print("written figures/fig_controls.svg")
